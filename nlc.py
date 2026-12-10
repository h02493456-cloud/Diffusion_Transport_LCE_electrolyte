"""
nlc.py  --  FEniCSx (dolfinx 0.9.x) routines used by all scripts in this project.

  build_mesh        gmsh mesh of  [electrolyte above a rough Li interface y=h(x)]
  tag_facets        facet tags for simple (rectangle / interval) test meshes
  solve_Q           Landau-de Gennes Q-tensor minimiser (5 independent components, 2D or 1D mesh)
  solve_theta       in-plane director-only (Oseen-Frank, one-constant) minimiser (used in week 6)
  solve_transport   steady anisotropic current problem  div(D(Q) grad phi)=0 with Robin kinetics at Li
  run_case          mesh -> orientation field -> transport -> hotspot metrics (one profile)

IMPORTANT: written for dolfinx 0.9.0 (conda-forge: fenics-dolfinx=0.9). The 0.10 API changed
(NonlinearProblem, LinearProblem, gmshio). All case parameters enter forms through
fem.Constant so FFCx compiles each form ONCE and reuses it across the whole sweep.
"""
import time
import numpy as np
import ufl
import gmsh
from mpi4py import MPI
from petsc4py import PETSc
from dolfinx import fem, mesh as dmesh, default_scalar_type
from dolfinx.fem.petsc import NonlinearProblem, LinearProblem
from dolfinx.nls.petsc import NewtonSolver
from dolfinx.io import gmshio

from nlc_metrics import S0, ldg_constants, interface_metrics, make_profile

TAG_LI, TAG_RIGHT, TAG_TOP, TAG_LEFT = 11, 12, 13, 14
COMM = MPI.COMM_SELF
DTS = (1.0, 10.0, 100.0, 1.0e3, 1.0e4)     # implicit-Euler pseudo-time steps (reduced units)


# ---------------------------------- meshing-------------------------------------------
def build_mesh(x, h, H=1.0, h_min=0.02, h_max=0.12, dist_max=0.6):
    """Electrolyte domain: bottom = spline through (x,h) (Li interface), top = line y=H."""
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("cell")
    geo = gmsh.model.geo
    Lx = float(x[-1])
    pts = [geo.addPoint(float(a), float(b), 0.0, h_min) for a, b in zip(x, h)]
    p_tr = geo.addPoint(Lx, H, 0.0, h_max)
    p_tl = geo.addPoint(0.0, H, 0.0, h_max)
    c_bot = geo.addSpline(pts)
    c_right = geo.addLine(pts[-1], p_tr)
    c_top = geo.addLine(p_tr, p_tl)
    c_left = geo.addLine(p_tl, pts[0])
    loop = geo.addCurveLoop([c_bot, c_right, c_top, c_left])
    surf = geo.addPlaneSurface([loop])
    geo.synchronize()
    for tag, c in ((TAG_LI, c_bot), (TAG_RIGHT, c_right), (TAG_TOP, c_top), (TAG_LEFT, c_left)):
        gmsh.model.addPhysicalGroup(1, [c], tag)
    gmsh.model.addPhysicalGroup(2, [surf], 1)
    fld = gmsh.model.mesh.field
    f1 = fld.add("Distance")
    fld.setNumbers(f1, "CurvesList", [c_bot])
    fld.setNumber(f1, "Sampling", 400)
    f2 = fld.add("Threshold")
    fld.setNumber(f2, "InField", f1)
    fld.setNumber(f2, "SizeMin", h_min)
    fld.setNumber(f2, "SizeMax", h_max)
    fld.setNumber(f2, "DistMin", 0.0)
    fld.setNumber(f2, "DistMax", dist_max)
    fld.setAsBackgroundMesh(f2)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.model.mesh.generate(2)
    out = gmshio.model_to_mesh(gmsh.model, COMM, 0, gdim=2)
    gmsh.finalize()
    msh, ft = (out.mesh, out.facet_tags) if hasattr(out, "mesh") else (out[0], out[2])
    msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)
    return msh, ft


def tag_facets(msh, markers):
    """markers: {tag: callable(x)->bool array}.  Returns facet meshtags (works for 1D and 2D)."""
    fdim = msh.topology.dim - 1
    idx, val = [], []
    for tag, fn in markers.items():
        f = dmesh.locate_entities_boundary(msh, fdim, fn)
        idx.append(f)
        val.append(np.full_like(f, tag))
    idx, val = np.concatenate(idx), np.concatenate(val)
    o = np.argsort(idx)
    msh.topology.create_connectivity(fdim, msh.topology.dim)
    return dmesh.meshtags(msh, fdim, idx[o], val[o])


# -------------------------------Q-tensor---------------------------------------------- 
def Qmat(c):
    """3x3 symmetric traceless matrix from 5 independent components (list/UFL vector)."""
    return ufl.as_matrix([[c[0], c[1], c[2]],
                          [c[1], c[3], c[4]],
                          [c[2], c[4], -c[0] - c[3]]])


def Q5_from_n(n, S=S0):
    n = np.asarray(n, float)
    n = n / np.linalg.norm(n)
    Q = S * (np.outer(n, n) - np.eye(3) / 3.0)
    return np.array([Q[0, 0], Q[0, 1], Q[0, 2], Q[1, 1], Q[1, 2]])


def _newton(F, J, u, bcs, rtol=1e-9, max_it=40):
    prob = NonlinearProblem(F, u, bcs=bcs, J=J)
    sol = NewtonSolver(COMM, prob)
    sol.convergence_criterion = "incremental"
    sol.rtol, sol.atol, sol.max_it = rtol, 1e-12, max_it
    ksp = sol.krylov_solver
    opts, pfx = PETSc.Options(), ksp.getOptionsPrefix()
    opts[f"{pfx}ksp_type"] = "preonly"
    opts[f"{pfx}pc_type"] = "lu"
    opts[f"{pfx}pc_factor_mat_solver_type"] = "mumps"   # change to "superlu"/"umfpack" if no MUMPS
    ksp.setFromOptions()
    return sol


def _gradient_flow(E, u, bcs, dts, verbose=False):
    """Minimise functional E(u): implicit-Euler gradient flow (robust start) then pure Newton."""
    V = u.function_space
    msh = V.mesh
    v = ufl.TestFunction(V)
    du = ufl.TrialFunction(V)
    dx = ufl.Measure("dx", domain=msh)
    inv_dt = fem.Constant(msh, default_scalar_type(0.0))
    u_old = fem.Function(V)
    F = inv_dt * ufl.inner(u - u_old, v) * dx + ufl.derivative(E, u, v)
    J = ufl.derivative(F, u, du)
    sol = _newton(F, J, u, bcs)

    def attempt(dt):
        """One implicit-Euler step of size dt (dt=None -> steady Newton). dolfinx 0.9 RAISES on
        non-convergence, so catch it and restore the previous state."""
        u_old.x.array[:] = u.x.array
        inv_dt.value = 0.0 if dt is None else 1.0 / dt
        try:
            n_it, ok = sol.solve(u)
        except RuntimeError:
            n_it, ok = -1, False
        if not ok:
            u.x.array[:] = u_old.x.array
        return n_it, ok

    # adaptive pseudo-time marching: grow the step 4x after a success, halve it after a failure
    t_end = float(dts[-1])
    dt, t, n_fail = float(dts[0]) / 10.0, 0.0, 0
    while t < t_end and dt > 1e-6:
        n_it, ok = attempt(dt)
        if verbose:
            print(f"   t={t:9.3g} dt={dt:9.3g} newton its={n_it} converged={ok}")
        if ok:
            t += dt
            dt = min(dt * 4.0, t_end)
            n_fail = 0
        else:
            dt *= 0.25
            n_fail += 1
            if n_fail > 8:
                raise RuntimeError("gradient flow stalled: step shrank below tolerance")
    # steady Newton to machine precision; if it fails, march a few more large steps and retry
    for tries in range(4):
        n_it, ok = attempt(None)
        if verbose:
            print(f"   steady Newton its={n_it} converged={ok}")
        if ok:
            return u
        for _ in range(5):
            attempt(t_end)
    raise RuntimeError("steady Newton did not converge after gradient-flow pre-conditioning")


def solve_Q(msh, ft, xi, dirichlet, weak=None, q0_fn=None, eps_escape=1e-3,
            dts=DTS, verbose=False):
    """Minimise the LdG energy.
    dirichlet : list of (facet_tag, n_vector)   strong anchoring  Q = S0 (n n - I/3)
    weak      : None or dict(tag=..., Omega=..., pretilt_deg=...)  Nobili-Durand surface energy
                (Ws/2)|Q-Qs|^2 with easy axis e = cos(tp) t + sin(tp) nu  (tp=0 planar, 90 homeotropic);
                needs a 2D mesh (uses the facet normal).
    q0_fn     : optional initial guess x -> (5,N);  default: uniform state of the first Dirichlet
                condition + tiny out-of-plane noise (eps_escape) so 3D 'escape' is not forbidden.
    Returns the dolfinx Function q (P1, 5 components) holding (Qxx,Qxy,Qxz,Qyy,Qyz)."""
    c = ldg_constants(xi)
    V = fem.functionspace(msh, ("Lagrange", 1, (5,)))
    q = fem.Function(V)
    fdim = msh.topology.dim - 1
    gdim = msh.geometry.dim
    # ---- initial guess----
    if q0_fn is None:
        q0 = Q5_from_n(dirichlet[0][1])
        rng = np.random.default_rng(1)
        def q0_fn(x):
            out = np.tile(q0[:, None], (1, x.shape[1]))
            out[2] += eps_escape * rng.standard_normal(x.shape[1])
            out[4] += eps_escape * rng.standard_normal(x.shape[1])
            return out
    q.interpolate(q0_fn)
    # ---- boundary conditions
    bcs = []
    for tag, n in dirichlet:
        g = fem.Function(V)
        qb = Q5_from_n(n)
        g.interpolate(lambda x, qb=qb: np.tile(qb[:, None], (1, x.shape[1])))
        dofs = fem.locate_dofs_topological(V, fdim, ft.find(tag))
        bcs.append(fem.dirichletbc(g, dofs))
    # ---- energy-------
    Aa, Bb, Cc = (fem.Constant(msh, default_scalar_type(c[k])) for k in ("A", "B", "C"))
    Ll = fem.Constant(msh, default_scalar_type(c["L"]))
    Qm = Qmat([q[i] for i in range(5)])
    trQ2 = ufl.inner(Qm, Qm)
    trQ3 = ufl.tr(Qm * Qm * Qm)
    f_b = 0.5 * Aa * trQ2 - Bb / 3.0 * trQ3 + 0.25 * Cc * trQ2**2
    gq = ufl.grad(q)
    f_e = 0
    for k in range(gdim):
        dQ = Qmat([gq[a, k] for a in range(5)])
        f_e += 0.5 * Ll * ufl.inner(dQ, dQ)
    dx = ufl.Measure("dx", domain=msh)
    E = (f_b + f_e) * dx
    if weak is not None:
        ds = ufl.Measure("ds", domain=msh, subdomain_data=ft)
        Ws = fem.Constant(msh, default_scalar_type(weak["Omega"] * c["L"]))   # Omega = Ws*l0/L
        th = np.deg2rad(weak["pretilt_deg"])
        cth = fem.Constant(msh, default_scalar_type(float(np.cos(th))))
        sth = fem.Constant(msh, default_scalar_type(float(np.sin(th))))
        nu = ufl.FacetNormal(msh)
        nu3 = ufl.as_vector([nu[0], nu[1], 0.0])
        t3 = ufl.as_vector([-nu[1], nu[0], 0.0])
        e = cth * t3 + sth * nu3
        Qs = S0 * (ufl.outer(e, e) - ufl.Identity(3) / 3.0)
        dQs = Qm - Qs
        E = E + 0.5 * Ws * ufl.inner(dQs, dQs) * ds(weak["tag"])
    _gradient_flow(E, q, bcs, dts, verbose)
    return q


def nodal_S_n(q):
    """Scalar order parameter S and director n at the nodes (from the largest eigenpair of Q)."""
    c = q.x.array.reshape(-1, 5)
    M = np.zeros((c.shape[0], 3, 3))
    M[:, 0, 0] = c[:, 0]; M[:, 0, 1] = M[:, 1, 0] = c[:, 1]; M[:, 0, 2] = M[:, 2, 0] = c[:, 2]
    M[:, 1, 1] = c[:, 3]; M[:, 1, 2] = M[:, 2, 1] = c[:, 4]; M[:, 2, 2] = -c[:, 0] - c[:, 3]
    w, v = np.linalg.eigh(M)
    return 1.5 * w[:, -1], v[:, :, -1]


# ------------------------------------ director-only model-----------------------------------------
def solve_theta(msh, ft, xi, Omega, pretilt_deg, top="planar", dts=DTS, verbose=False):
    """In-plane one-constant director n=(cos th, sin th): E = K/2 |grad th|^2 + W_RP/2 sin^2(th - th_e).
    th_e = alpha - pretilt, alpha = tangent angle. top: 'planar' (th=0) or 'homeotropic' (th=-pi/2).
    K, W_RP are taken from the same reduced LdG constants -> direct comparison with solve_Q."""
    c = ldg_constants(xi)
    V = fem.functionspace(msh, ("Lagrange", 1))
    th = fem.Function(V)
    th_top = 0.0 if top == "planar" else -np.pi / 2
    th.interpolate(lambda x: th_top * (x[1] - x[1].min()) / max(np.ptp(x[1]), 1e-12))
    fdim = msh.topology.dim - 1
    g = fem.Function(V)
    g.x.array[:] = th_top
    dofs = fem.locate_dofs_topological(V, fdim, ft.find(TAG_TOP))
    bcs = [fem.dirichletbc(g, dofs)]
    K = fem.Constant(msh, default_scalar_type(c["K"]))
    Wrp = fem.Constant(msh, default_scalar_type(Omega * c["K"]))
    tp = fem.Constant(msh, default_scalar_type(float(np.deg2rad(pretilt_deg))))
    nu = ufl.FacetNormal(msh)
    alpha = ufl.atan2(nu[0], -nu[1])
    ds = ufl.Measure("ds", domain=msh, subdomain_data=ft)
    dx = ufl.Measure("dx", domain=msh)
    E = 0.5 * K * ufl.inner(ufl.grad(th), ufl.grad(th)) * dx \
        + 0.5 * Wrp * ufl.sin(th - alpha + tp) ** 2 * ds(TAG_LI)
    _gradient_flow(E, th, bcs, dts, verbose)
    return th


# ------------------------------------- transport----------------------------------------
def solve_transport(msh, ft, Qxx, Qxy, Qyy, r, Wa, return_phi=False):
    """Steady current problem: div(D grad phi)=0 in the electrolyte,
         phi = 1 on the top (counter) electrode,
         J.nu = Wa * phi  (linear kinetics) on the Li interface   (phi=0 = Li potential),
         zero flux on the lateral sides.
    D(Q) = I + (delta/S0) * Q_inplane,  delta = 3(r-1)/(r+2)  ->  D_par/D_perp = r, mean eigenvalue = 1.
    Qxx,Qxy,Qyy : UFL expressions.   Returns interface nodal (x, y, i_n) with i_n = Wa*phi."""
    W = fem.functionspace(msh, ("Lagrange", 1))
    fdim = msh.topology.dim - 1
    phi, w = ufl.TrialFunction(W), ufl.TestFunction(W)
    delta = fem.Constant(msh, default_scalar_type(3.0 * (r - 1.0) / (r + 2.0)))
    k = fem.Constant(msh, default_scalar_type(Wa))
    D = ufl.as_matrix([[1 + delta / S0 * Qxx, delta / S0 * Qxy],
                       [delta / S0 * Qxy, 1 + delta / S0 * Qyy]])
    dx = ufl.Measure("dx", domain=msh)
    ds = ufl.Measure("ds", domain=msh, subdomain_data=ft)
    a = ufl.inner(D * ufl.grad(phi), ufl.grad(w)) * dx + k * phi * w * ds(TAG_LI)
    Lf = fem.Constant(msh, default_scalar_type(0.0)) * w * dx
    top = fem.locate_dofs_topological(W, fdim, ft.find(TAG_TOP))
    bc = fem.dirichletbc(default_scalar_type(1.0), top, W)
    prob = LinearProblem(a, Lf, bcs=[bc], petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    ph = prob.solve()
    dofs = fem.locate_dofs_topological(W, fdim, ft.find(TAG_LI))
    xyz = W.tabulate_dof_coordinates()[dofs]
    out = (xyz[:, 0], xyz[:, 1], Wa * ph.x.array[dofs])
    return (out + (ph,)) if return_phi else out


# ----------------------------------- one full case------------------------------------------
def run_case(x, h, xi, Omega, pretilt_deg, top, r, Wa, H=1.0, model="Q",
             margin=0.5, thr=1.5, hmin_cap=(0.012, 0.05), return_fields=False):
    """profile (x,h) -> mesh -> orientation field (Q or theta) -> anisotropic transport -> metrics."""
    t0 = time.time()
    hmin = float(np.clip(xi / 2.0, *hmin_cap))
    msh, ft = build_mesh(x, h, H=H, h_min=hmin, h_max=0.15, dist_max=0.6)
    top_n = (1, 0, 0) if top == "planar" else (0, 1, 0)
    S_rng = (np.nan, np.nan)
    if abs(r - 1.0) < 1e-12:                          # isotropic reference: no orientation solve
        Qxx = Qxy = Qyy = fem.Constant(msh, default_scalar_type(0.0))
        fields = None
    elif model == "Q":
        # Initial guess: director rotates SMOOTHLY from the top direction to the interface easy axis,
        # always the short way round. Without it the two mirror-image rotation senses (+90 / -90 deg) are
        # degenerate in 2D, and the solver can mix them -> a spurious domain wall with S ~ 0.2.
        th_top = 0.0 if top == "planar" else np.pi / 2
        th_bot = -np.deg2rad(pretilt_deg)               # easy axis angle at a flat Li interface
        th_bot += np.pi * np.round((th_top - th_bot) / np.pi)
        rng_ = np.random.default_rng(1)

        def q0(xx, th_top=th_top, th_bot=th_bot):
            rel = np.clip(xx[1] / H, 0.0, 1.0)
            th = th_bot + (th_top - th_bot) * rel
            c_, s_ = np.cos(th), np.sin(th)
            out = np.zeros((5, xx.shape[1]))
            out[0] = S0 * (c_ * c_ - 1.0 / 3.0)
            out[1] = S0 * c_ * s_
            out[3] = S0 * (s_ * s_ - 1.0 / 3.0)
            out[2] = 1e-3 * rng_.standard_normal(xx.shape[1])
            out[4] = 1e-3 * rng_.standard_normal(xx.shape[1])
            return out

        q = solve_Q(msh, ft, xi, dirichlet=[(TAG_TOP, top_n)], q0_fn=q0,
                    weak=dict(tag=TAG_LI, Omega=Omega, pretilt_deg=pretilt_deg))
        S, _ = nodal_S_n(q)
        S_rng = (float(S.min()), float(S.max()))
        Qxx, Qxy, Qyy = q[0], q[1], q[3]
        fields = q
    elif model == "theta":
        th = solve_theta(msh, ft, xi, Omega, pretilt_deg, top)
        Qxx = S0 * (ufl.cos(th) ** 2 - 1.0 / 3.0)
        Qxy = S0 * ufl.cos(th) * ufl.sin(th)
        Qyy = S0 * (ufl.sin(th) ** 2 - 1.0 / 3.0)
        fields = th
    else:
        raise ValueError(model)
    xi_, yi_, i_n = solve_transport(msh, ft, Qxx, Qxy, Qyy, r, Wa)
    m = interface_metrics(xi_, yi_, i_n, float(x[-1]), margin=margin, thr=thr, V=1.0, H=H, Wa=Wa)
    m.update(S_min=S_rng[0], S_max=S_rng[1], n_cells=int(msh.topology.index_map(2).size_local),
             seconds=time.time() - t0)
    if return_fields:
        return m, dict(msh=msh, ft=ft, fields=fields, x=xi_, y=yi_, i=i_n)
    return m
