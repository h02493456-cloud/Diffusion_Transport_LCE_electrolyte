"""
nlc_metrics.py  --  pure-numpy helpers (NO FEniCSx needed, safe to import anywhere)

Contents
  * reduced Landau-de Gennes (LdG) constants and the nematic coherence length xi
  * periodic Gaussian rough-profile generator (same algorithm as week3_make_profiles.m)
  * interface current-density metrics (hotspot statistics, area-specific resistance)

REDUCED UNITS (used everywhere in this project)
  length unit  l0 = 1   (think: the characteristic bump wavelength / roughness scale)
  LdG bulk     f = A/2 tr(Q^2) - B/3 tr(Q^3) + C/4 (tr Q^2)^2,   Q = S (n n - I/3)
  B = C = 1, S0 = 0.6, A chosen so that S0 is the bulk minimum   (A = -0.04)
  elastic      (L/2) |grad Q|^2   ->   one-constant Frank constant  K = 2 L S0^2
  coherence    xi^2 = (2L/3) / f''(S0)      (we PRESCRIBE xi/l0 and derive L)
  anchoring    surface energy (Ws/2)|Q - Qs|^2  ->  Rapini-Papoular  W_RP = 2 Ws S0^2
  Omega  = W_RP l0 / K = Ws l0 / L    (anchoring strength relative to elasticity; the
                                        extrapolation length is l0/Omega)
"""
import numpy as np

S0 = 0.6
B_LDG = 1.0
C_LDG = 1.0
A_LDG = (2 * B_LDG * S0 - 4 * C_LDG * S0**2) / 6.0      # = -0.04


def fpp_S0():
    """Second derivative of f(S)=A S^2/3 - 2B S^3/27 + C S^4/9 at S0."""
    return 2 * A_LDG / 3 - 4 * B_LDG * S0 / 9 + 4 * C_LDG * S0**2 / 3


def ldg_constants(xi):
    """LdG constants (reduced units) that give nematic coherence length xi (in units of l0)."""
    L = 1.5 * fpp_S0() * xi**2
    return dict(A=A_LDG, B=B_LDG, C=C_LDG, L=L, S0=S0, K=2 * L * S0**2)


def make_profile(Lx=4.0, N=400, rms=0.05, lc=0.25, seed=0):
    """Periodic Gaussian random profile h(x), autocorrelation ~ exp(-r^2/lc^2), exact rms.
    Returns x (N+1 points, x[-1]=Lx) and h (h[-1]=h[0])."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(N)
    k = 2 * np.pi * np.fft.fftfreq(N, d=Lx / N)
    h = np.fft.ifft(np.fft.fft(w) * np.exp(-(k * lc) ** 2 / 8.0)).real
    h -= h.mean()
    h *= rms / h.std()
    x = np.arange(N) * Lx / N
    return np.append(x, Lx), np.append(h, h[0])


def load_or_make_profile(bank_dir, Lx, N, rms, lc, seed):
    """Read a unit-rms profile written by week3_make_profiles.m if available, else generate."""
    if bank_dir:
        import os
        f = os.path.join(bank_dir, f"prof_lc{lc:.2f}_s{seed:03d}.csv")
        if os.path.exists(f):
            d = np.loadtxt(f, delimiter=",", skiprows=1)
            return d[:, 0], rms * d[:, 1]
    return make_profile(Lx, N, rms, lc, seed)


def interface_metrics(x, y, i_n, Lx, margin=0.5, thr=1.5, V=1.0, H=1.0, Wa=1.0):
    """Metrics of the normal current density i_n along the Li interface.
    x, y, i_n : nodal values on the interface (any order)
    margin    : width excluded at both lateral ends (side-wall artefacts)
    thr       : hotspot if i_n > thr * (mean i_n in the central region)
    ASR_rel   : area-specific resistance relative to a FLAT ISOTROPIC interface (=1)."""
    o = np.argsort(x)
    x, y, i_n = x[o], y[o], i_n[o]
    seg = np.hypot(np.diff(x), np.diff(y))
    w = np.zeros_like(x)
    w[:-1] += 0.5 * seg
    w[1:] += 0.5 * seg
    I_tot = np.sum(w * i_n)                      # current through the whole interface
    asr = V / (I_tot / Lx)                       # per projected area
    asr_ref = H + 1.0 / Wa                       # flat, isotropic (sigma_mean = 1)
    m = (x >= margin) & (x <= Lx - margin)
    wc, ic = w[m], i_n[m]
    mean = np.sum(wc * ic) / np.sum(wc)
    rel = ic / mean
    cv = np.sqrt(np.sum(wc * (rel - 1.0) ** 2) / np.sum(wc))
    hot = rel > thr
    d = np.diff(np.concatenate(([0], hot.astype(int), [0])))
    n_runs = int(np.sum(d == 1))
    return dict(ff_max=float(rel.max()), cv=float(cv),
                hot_frac=float(np.sum(wc[hot]) / np.sum(wc)),
                hot_dens=float(n_runs / (x[m][-1] - x[m][0])),
                asr_rel=float(asr / asr_ref), mean_i=float(mean))
