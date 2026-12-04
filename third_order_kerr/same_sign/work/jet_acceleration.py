"""Exact-arithmetic speedups for node evaluations (import once in a process; patches modes.swsh_jet and modes.radial_jet):
 - swsh_jet results cached per (s, l, m, jet coefficients of theta): nodes share their theta values;
 - radial_jet's 2500-term Horner sum done on univariate Taylor coefficients (u depends on r only), then embedded.
Checked against the originals in t_speedups.py (differences at roundoff level)."""
import numpy as np
import jets as J
import modes as M

_orig_swsh = M.swsh_jet
_orig_radial = M.radial_jet
_cache = {}
_bcache = {}


def _binom(L, k):
    key = (L, k)
    if key not in _bcache:
        from scipy.special import comb
        _bcache[key] = comb(np.arange(L), k, exact=False)
    return _bcache[key]


def swsh_jet_cached(s, l, m, th):
    key = (s, l, m, th.N, th.c.tobytes())
    v = _cache.get(key)
    if v is None:
        if len(_cache) > 200000:
            _cache.clear()
        v = _orig_swsh(s, l, m, th)
        _cache[key] = v
    return v


def _r_only(jt):
    c = jt.c
    return np.allclose(c[:, 1:], 0) if c.shape[1] > 1 else True


def radial_jet_fast(w, chi, s, m, a_n, r, hfac=False):
    if not _r_only(r):
        return _orig_radial(w, chi, s, m, a_n, r, hfac)
    N = r.N
    wL, aL = 2 * w, chi / 2
    b = np.sqrt(1 - 4 * aL * aL)
    rp, rm = (1 + b) / 2, (1 - b) / 2
    sigp = (wL * rp - aL * m) / b
    rL = r * 0.5
    u = (rL - rp) / (rL - rm)
    expo = 1j * wL * rL + (-1 - s + 1j * wL + 1j * sigp) * J.log(rL - rm) + (-s - 1j * sigp) * J.log(rL - rp)
    if hfac:
        expo = expo - 1j * w * (r + 2 * J.log(r))
    pref = J.exp(expo)
    uc = u.c[:, 0]
    u0 = uc[0]
    n = np.arange(len(a_n))
    # derivatives f^(k)(u0)/k! of f(u) = sum a_n u^n, k = 0..N (vectorized), then compose with du = u - u0
    dk = np.zeros(N + 1, complex)
    for k in range(N + 1):
        dk[k] = np.sum(a_n[k:] * _binom(len(a_n), k)[k:] * u0 ** (n[k:] - k))
    du = uc.copy(); du[0] = 0.0
    acc = np.zeros(N + 1, complex); acc[0] = dk[0]
    pw = np.zeros(N + 1, complex); pw[0] = 1.0
    for k in range(1, N + 1):
        newp = np.zeros(N + 1, complex)
        for i in range(N + 1):
            newp[i:] += pw[i] * du[:N + 1 - i]
        pw = newp
        acc += dk[k] * pw
    c = np.zeros_like(r.c, dtype=complex)
    c[:, 0] = acc
    return pref * J.Jet(c, N)


def install():
    M.swsh_jet = swsh_jet_cached
    M.radial_jet = radial_jet_fast


install()
