"""Kerr QNM data for spin weight s = +-2 in M = 1 units (Leaver 1985; angular part in a spin-weighted
spherical basis).  Leaver's radial recurrence is used in its native 2M = 1 units internally.

Conventions: modes e^{-i w t + i m phi}; angular equation
  (1/sin)(sin S')' + [c^2 cos^2 - 2 c s cos + s + A - (m + s cos)^2/sin^2] S = 0,  c = a w,
A = l(l+1) - s(s+1) at c = 0; Teukolsky lambda = A + a^2 w^2 - 2 a m w.
"""
import numpy as np
from math import factorial, comb, pi
from scipy.optimize import fsolve
import jets as J


# ----------------------------------------------------------------- spin-weighted spherical harmonics
def swsh_jet(s, l, m, th):
    """Goldberg formula for sYlm(theta) (phi factor omitted) on a theta jet; -2Y22 = sqrt(5/64pi)(1+cos)^2."""
    half = th * 0.5
    sh, ch = J.sin(half), J.cos(half)
    pref = (-1) ** m * np.sqrt(factorial(l + m) * factorial(l - m) * (2 * l + 1)
                               / (4 * pi * factorial(l + s) * factorial(l - s)))
    out = J.Jet.const(0.0, th.N)
    for r in range(0, l - s + 1):
        k2 = r + s - m
        if k2 < 0 or k2 > l + s:
            continue
        k = 2 * r + s - m
        term = comb(l - s, r) * comb(l + s, k2) * (-1) ** (l - r - s)
        out = out + term * (sh ** (2 * l - k)) * (ch ** k)
    return out * pref


def swsh_vals(s, l, m, th):
    """Values on an array of theta (numpy, not jets)."""
    th = np.asarray(th, float)
    l, m, s = int(l), int(m), int(s)
    pref = (-1) ** m * np.sqrt(factorial(l + m) * factorial(l - m) * (2 * l + 1)
                               / (4 * pi * factorial(l + s) * factorial(l - s)))
    sh, ch = np.sin(th / 2), np.cos(th / 2)
    out = np.zeros_like(th)
    for r in range(0, l - s + 1):
        k2 = r + s - m
        if k2 < 0 or k2 > l + s:
            continue
        k = 2 * r + s - m
        out += comb(l - s, r) * comb(l + s, k2) * (-1) ** (l - r - s) * sh ** (2 * l - k) * ch ** k
    return pref * out


_GL = np.polynomial.legendre.leggauss(120)


from functools import lru_cache


@lru_cache(None)
def angular_matrices(s, m, lmax):
    lmin = max(abs(s), abs(m))
    ls = np.arange(lmin, lmax + 1)
    x, w = _GL
    th = np.arccos(x)
    Y = np.array([swsh_vals(s, int(l), m, th) for l in ls])  # real
    W = 2 * pi * w
    X1 = (Y * x * W) @ Y.T
    X2 = (Y * x * x * W) @ Y.T
    G = (Y * W) @ Y.T
    return ls, X1, X2, G


def spheroidal(s, l, m, c, lmax=16):
    """Eigenvalue A and spherical coefficients b (sum |b|^2 = 1, b_l real > 0) of sS_lm(theta; c)."""
    ls, X1, X2, G = angular_matrices(s, m, lmax)
    assert np.allclose(G, np.eye(len(ls)), atol=1e-11), "sYlm not orthonormal"
    Mmat = np.diag(ls * (ls + 1) - s * (s + 1)).astype(complex) - c * c * X2 + 2 * c * s * X1
    vals, vecs = np.linalg.eig(Mmat)
    target = l * (l + 1) - s * (s + 1)
    # follow the branch continuously from c = 0 by choosing the vector with largest weight at index l
    idx = int(np.argmax(np.abs(vecs[list(ls).index(l), :])))
    A = vals[idx]
    b = vecs[:, idx]
    b = b / np.sqrt(np.sum(np.abs(b) ** 2))
    k = list(ls).index(l)
    b = b * np.exp(-1j * np.angle(b[k]))
    return A, ls, b


def spheroidal_jet(s, m, ls, b, th):
    out = J.Jet.const(0.0, th.N)
    for l, bl in zip(ls, b):
        if abs(bl) < 1e-18:
            continue
        out = out + bl * swsh_jet(s, int(l), m, th)
    return out


# ----------------------------------------------------------------- Leaver radial recurrence (2M = 1)
def _coeffs(wL, aL, s, m, A):
    b = np.sqrt(1 - 4 * aL * aL)
    D = wL / 2 - aL * m
    c0 = 1 - s - 1j * wL - 2j / b * D
    c1 = -4 + 2j * wL * (2 + b) + 4j / b * D
    c2 = s + 3 - 3j * wL - 2j / b * D
    c3 = wL ** 2 * (4 + 2 * b - aL ** 2) - 2 * aL * m * wL - s - 1 + (2 + b) * 1j * wL - A + (4 * wL + 2j) / b * D
    c4 = s + 1 - 2 * wL ** 2 - (2 * s + 3) * 1j * wL - (4 * wL + 2j) / b * D
    return c0, c1, c2, c3, c4


def _abg(n, cs):
    c0, c1, c2, c3, c4 = cs
    al = n * n + (c0 + 1) * n + c0
    be = -2 * n * n + (c1 + 2) * n + c3
    ga = n * n + (c2 - 3) * n + c4 - c2 + 2
    return al, be, ga


def radial_cf(w, chi, s, m, A, depth=4000):
    """Leaver's radial continued-fraction residual (fundamental-mode form), w in M=1 units."""
    wL, aL = 2 * w, chi / 2
    cs = _coeffs(wL, aL, s, m, A)
    n = np.arange(depth + 1)
    al, be, ga = _abg(n, cs)
    # tail via Nollert's leading term is unnecessary at this depth; start from zero
    t = 0j
    for k in range(depth, 0, -1):
        t = al[k - 1] * ga[k] / (be[k] - t)
    return (be[0] - t) / be[0]


def qnm(chi, l, m, n_overtone=0, s=-2, w_guess=None, depth=4000):
    def resid(v):
        w = v[0] + 1j * v[1]
        A, _, _ = spheroidal(s, l, m, chi * w)
        r = radial_cf_overtone(w, chi, s, m, A, n_overtone, depth)
        return [r.real, r.imag]
    v = fsolve(resid, [w_guess.real, w_guess.imag], xtol=1e-15)
    w = v[0] + 1j * v[1]
    A, ls, b = spheroidal(s, l, m, chi * w)
    return w, A, ls, b


def radial_cf_overtone(w, chi, s, m, A, nov, depth=4000):
    """Inverted continued fraction (Leaver) for overtone index nov."""
    wL, aL = 2 * w, chi / 2
    cs = _coeffs(wL, aL, s, m, A)
    n = np.arange(depth + 1)
    al, be, ga = _abg(n, cs)
    t = 0j
    for k in range(depth, nov, -1):
        t = al[k - 1] * ga[k] / (be[k] - t)
    # downward part
    u = 0j
    if nov > 0:
        u = al[0] * ga[1] / be[0]
        for k in range(1, nov):
            u = al[k] * ga[k + 1] / (be[k] - u)
        # u is the finite CF from the top; Leaver: beta_n - u_n - t_n = 0
    return (be[nov] - u - t) / be[nov]


def leaver_coeffs(w, chi, s, m, A, nterms=2500):
    """Minimal solution a_n (a_0 = 1) via backward ratios."""
    wL, aL = 2 * w, chi / 2
    cs = _coeffs(wL, aL, s, m, A)
    n = np.arange(nterms + 2)
    al, be, ga = _abg(n, cs)
    ratio = np.zeros(nterms + 2, complex)   # ratio[k] = a_k / a_{k-1}
    t = 0j
    for k in range(nterms + 1, 0, -1):
        t = -ga[k] / (be[k] + al[k] * t)
        ratio[k] = t
    a = np.ones(nterms + 1, complex)
    for k in range(1, nterms + 1):
        a[k] = a[k - 1] * ratio[k]
    # consistency with the n=0 equation: beta0 a0 + alpha0 a1 = 0
    eq0 = (be[0] + al[0] * a[1]) / be[0]
    return a, eq0


def radial_jet(w, chi, s, m, a_n, r, hfac=False):
    """Leaver series R(r) as a jet in r (M=1 coordinate); R(r) := R_Leaver(r/2).
    hfac=True returns R(r) exp(-i w h(r)), h = r + 2 log r (hyperboloidal phase factored out analytically)."""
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
    acc = J.Jet.const(0.0, r.N)
    for an in a_n[::-1]:
        acc = acc * u + an
    return pref * acc


def radial_residual(w, chi, s, m, A, R, r):
    """Teukolsky radial equation residual (M=1) for a jet R(r); returns value and scale."""
    a = chi
    Delta = r * r - 2 * r + a * a
    K = (r * r + a * a) * w - a * m
    lam = A + a * a * w * w - 2 * a * m * w
    Rp = R.dr()
    term1 = (Delta ** (s + 1) * Rp).dr() * (Delta ** (-s))
    V = (K * K - 2j * s * (r - 1) * K) / Delta + 4j * s * w * r - lam
    res = term1 + V * R
    scale = abs(term1.val) + abs((V * R).val)
    return res.val, scale


def leaver_forward(w, chi, s, m, A, nterms=2500):
    """Horizon-regular (ingoing) solution at ANY frequency: forward recurrence from a_0 = 1."""
    wL, aL = 2 * w, chi / 2
    cs = _coeffs(wL, aL, s, m, A)
    a = np.zeros(nterms + 1, complex)
    a[0] = 1.0
    al, be, ga = _abg(0, cs)
    a[1] = -be * a[0] / al
    for n in range(1, nterms):
        al, be, ga = _abg(n, cs)
        a[n + 1] = -(be * a[n] + ga * a[n - 1]) / al
    return a


def leaver_c(w, chi, s, m, A):
    return _coeffs(2 * w, chi / 2, s, m, A)
