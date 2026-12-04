"""Static-constellation LISA response for short (ringdown) signals: single-link transfer, first-generation TDI X, Y, Z
(equal arms, X1.5) -> A, E; A/E noise from the SciRD-style OMS/acceleration budget (Babak, Hewitson & Petiteau 2021,
arXiv:2108.01167, TDI 1.5 equal-arm expressions) plus the 4-yr Galactic confusion of Robson, Cornish & Liu (2019),
arXiv:1803.01944, Eq. (14) and Table I.

Single link (emitter s -> receiver r, unit vector n from s to r, propagation direction k, positions in light-seconds,
Fourier convention x(t) = int x~(f) exp(-2 pi i f t) df, so a delay tau multiplies by exp(+2 pi i f tau)):
    y_rs(f) = i pi f L sinc(pi f L (1 - k.n)) exp(i pi f (L + k.(x_s + x_r))) n^i n^j h~_ij(f)
TDI (y_ij = received at i from j, D = exp(2 pi i f L)):  X = (1 - D^2)[(y_12 + D y_21) - (y_13 + D y_31)], Y, Z cyclic;
    A = (Z - X)/sqrt2, E = (X - 2Y + Z)/sqrt6.
Noise (fractional frequency, x = 2 pi f L):  S_A = S_E = 8 sin^2 x [(2 + cos x) S_oms + 2 (3 + 2 cos x + cos 2x) S_acc],
    S_oms = (15 pm)^2 (1 + (2 mHz/f)^4) (2 pi f/c)^2,  S_acc = (3 fm/s^2)^2 (1 + (0.4 mHz/f)^2)(1 + (f/8 mHz)^4)/(2 pi f c)^2.
Galactic confusion is added as S_conf(f) R_avg(f) / norm, where R_avg is the sky- and polarization-averaged A response
and norm makes S_A/R_avg equal Robson's instrument S_n at 3 mHz (checked over the band in __main__).
The ringdown lasts minutes to hours, so the constellation is static (no orbital modulation).
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import numpy as np

C_LIGHT = 299792458.0
L_ARM = 2.5e9 / C_LIGHT                   # arm length in seconds (8.339 s)
F_STAR = 1 / (2 * np.pi * L_ARM)          # transfer frequency 19.09 mHz


def sc_positions():
    """Spacecraft positions (light-seconds), equilateral triangle of side L_ARM in the x-y plane, centroid at 0."""
    R = L_ARM / np.sqrt(3)
    ang = np.radians([90.0, 210.0, 330.0])
    return np.array([[R * np.cos(a), R * np.sin(a), 0.0] for a in ang])


def wave_basis(theta, phi, psi):
    """Propagation vector k (from the source towards the detector) and polarization vectors p, q.
    The source lies in direction nhat = (sin th cos ph, sin th sin ph, cos th); k = -nhat."""
    nhat = np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])
    p0 = np.array([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi), -np.sin(theta)])
    q0 = np.array([-np.sin(phi), np.cos(phi), 0.0])
    p = np.cos(psi) * p0 + np.sin(psi) * q0
    q = -np.sin(psi) * p0 + np.cos(psi) * q0
    return -nhat, p, q


def tdi_ae_response(f, theta, phi, psi):
    """Complex response (R_A+, R_Ax, R_E+, R_Ex) on frequencies f [Hz] for a source at (theta, phi), polarization psi."""
    x = sc_positions()
    k, p, q = wave_basis(theta, phi, psi)
    D = np.exp(2j * np.pi * f * L_ARM)

    def link(r, s):              # received at r from s (0-based spacecraft indices)
        n = (x[r] - x[s]) / np.linalg.norm(x[r] - x[s])
        kn = k @ n
        fac = 1j * np.pi * f * L_ARM * np.sinc(f * L_ARM * (1 - kn)) * np.exp(1j * np.pi * f * (L_ARM + k @ (x[s] + x[r])))
        return fac * ((n @ p) ** 2 - (n @ q) ** 2), fac * (2 * (n @ p) * (n @ q))   # (+, x)

    y = {(r, s): link(r, s) for r in range(3) for s in range(3) if r != s}

    def michelson(i, j, k_):     # (1 - D^2)[(y_ij + D y_ji) - (y_ik + D y_ki)]  (spacecraft i, arms to j and k)
        out = []
        for pol in (0, 1):
            out.append((1 - D ** 2) * ((y[(i, j)][pol] + D * y[(j, i)][pol]) - (y[(i, k_)][pol] + D * y[(k_, i)][pol])))
        return out

    X = michelson(0, 1, 2)
    Y = michelson(1, 2, 0)
    Z = michelson(2, 0, 1)
    A = [(Z[a] - X[a]) / np.sqrt(2) for a in (0, 1)]
    E = [(X[a] - 2 * Y[a] + Z[a]) / np.sqrt(6) for a in (0, 1)]
    return A[0], A[1], E[0], E[1]


def noise_AE(f):
    """Instrument PSD of A (= E) in fractional frequency for the TDI 1.5 equal-arm combination above."""
    xx = 2 * np.pi * f * L_ARM
    s_oms = (15e-12) ** 2 * (1 + (2e-3 / f) ** 4) * (2 * np.pi * f / C_LIGHT) ** 2
    s_acc = (3e-15) ** 2 * (1 + (4e-4 / f) ** 2) * (1 + (f / 8e-3) ** 4) / (2 * np.pi * f * C_LIGHT) ** 2
    return 8 * np.sin(xx) ** 2 * ((2 + np.cos(xx)) * s_oms + 2 * (3 + 2 * np.cos(xx) + np.cos(2 * xx)) * s_acc)


def robson_sn(f, confusion=True):
    """Robson, Cornish & Liu (2019) sky-averaged sensitivity S_n(f) [1/Hz], Eqs. (1)-(2), (10)-(14), 4-yr confusion."""
    Lm = 2.5e9
    p_oms = (1.5e-11) ** 2 * (1 + (2e-3 / f) ** 4)
    p_acc = (3e-15) ** 2 * (1 + (4e-4 / f) ** 2) * (1 + (f / 8e-3) ** 4)
    sn = 10 / (3 * Lm ** 2) * (p_oms + 2 * (1 + np.cos(f / F_STAR) ** 2) * p_acc / (2 * np.pi * f) ** 4) * \
        (1 + 0.6 * (f / F_STAR) ** 2)
    if confusion:
        sn = sn + robson_confusion(f)
    return sn


def robson_confusion(f):
    alpha, beta, kappa, gamma, fk = 0.138, -221.0, 521.0, 1680.0, 0.00113
    out = 9e-45 * f ** (-7 / 3) * np.exp(-f ** alpha + beta * f * np.sin(kappa * f)) * (1 + np.tanh(gamma * (fk - f)))
    return np.where(f < 0.02, out, 0.0)


def averaged_response(f, nsky=400, seed=1):
    """Sky- and polarization-averaged |R_A+|^2 (= |R_Ax|^2 = E's) by Monte Carlo over isotropic directions."""
    rng = np.random.default_rng(seed)
    acc = np.zeros_like(f)
    for _ in range(nsky):
        th = np.arccos(rng.uniform(-1, 1))
        ph = rng.uniform(0, 2 * np.pi)
        ps = rng.uniform(0, np.pi)
        ap, ax, ep, ex = tdi_ae_response(f, th, ph, ps)
        acc += (abs(ap) ** 2 + abs(ax) ** 2 + abs(ep) ** 2 + abs(ex) ** 2) / 4
    return acc / nsky


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    f = np.logspace(-4, np.log10(0.3), 60)
    R = averaged_response(f, nsky=2000)
    seff = noise_AE(f) / R
    rob = robson_sn(f, confusion=False)
    norm = np.interp(np.log(3e-3), np.log(f), seff / rob)
    print(f"f* = {F_STAR*1e3:.3f} mHz; normalization S_A/R_avg / S_n(Robson) at 3 mHz = {norm:.5f}")
    print("   f [mHz]   (S_A/R_avg)/(norm S_n^Robson)   R_avg(f)/R_avg(1e-4)")
    for fi, a, r in zip(f[::4], (seff / rob / norm)[::4], (R / R[0])[::4]):
        print(f"  {fi*1e3:9.4f}   {a:8.4f}                      {r:.4e}")
