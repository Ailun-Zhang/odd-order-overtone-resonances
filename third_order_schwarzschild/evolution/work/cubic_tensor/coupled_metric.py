'RW gauge reconstruction, including time-dependent areal monopole and axial dipole. From radial.'
import numpy as np
from radial import OMEGA
CHANNELS = [(0,0),(1,0),(2,0),(3,0),(4,0),(4,4)]
NU=OMEGA-OMEGA.conjugate()
DRIVE=OMEGA+NU


def freq(m):
    return 2 * OMEGA if m == 4 else NU


def metric_fields(panel, lm, q, psi, dpsi):
    """Raw RW master and physical MP projections -> factored gauge-fixed metric components."""
    l, m = lm
    r = panel.r
    w = freq(m)
    s = -1j*w
    f = 1-2/r
    zero = np.zeros_like(r, dtype=complex)
    if l == 0:
        # Areal monopole in exterior Schwarzschild coordinates, h_tt=K=0.
        hrr = -r*q["Qtr"]/(f*s)
        htr = r/(2*s*f)*(q["Qrr"]+f*f*hrr/r**2)
        return [zero, htr, hrr, zero]
    if l == 1:
        # Axial h_t=0 radial metric, at nonzero Fourier frequency.
        return [zero, q["Pr"]/s**2]
    lam = l*(l+1)
    mu = lam-2
    if l%2:
        curl = mu*psi/(2*r)
        dcurl = mu*(dpsi-psi/r)/(2*r)
        ht = f*r*r/mu*(dcurl+2*curl/r-q["Pt"])
        hr = r*r/(f*mu)*(q["Pr"]+s*curl)
        return [ht, hr]
    cap = mu+6/r
    n = mu/2
    coef = (n*(n+1)*r*r+3*n*r+6)/(r*r*(n*r+3))
    k = f*dpsi+coef*psi-4*r*r*f*f*q["Qtt"]/(lam*cap)
    hrr = r*panel.dr(w,k)/f+cap*(lam*psi/(2*r)-k)/(2*f*f)
    htr = s*(r*k-cap*psi/2)/f-2*r*r*q["Qtr"]/lam
    htt = f*(q["Qsharp"]+f*hrr)
    return [htt, htr, hrr, r*r*k]

