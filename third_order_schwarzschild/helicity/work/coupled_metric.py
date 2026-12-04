"""Reconstruct the sourced metric and project the cubic Einstein source on finite radial panels.

Use ordinary metric coefficients, g=g0+a h+ + b h- + a² h20 + ab h11 + ... .
Each numerical array on a radial panel has the hyperboloidal phase removed.
Schwarzschild radial derivatives at fixed t restore that phase by the chain rule.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


from functools import lru_cache
from pathlib import Path
import csv
import sys
import numpy as np
from scipy.fft import dct
from numpy.polynomial import chebyshev as ch

HERE = Path(__file__).resolve().parent
for directory in ("einstein", "quadratic"):
    sys.path.insert(0, str(HERE / directory))
from curvature import ZERO, einstein
from projections import (FIELDS, background, even_metric, odd_metric, project, quadrature,
                         quadratic_projections, master_source, tensor_coefficients)
from radial import OMEGA, height
from radial_fields import factored_masters

DATA = HERE.parent / "data"
CHANNELS = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 4)]
NU = OMEGA - OMEGA.conjugate()
DRIVE = 2 * OMEGA - OMEGA.conjugate()


def freq(m):
    return 2 * OMEGA if m == 4 else NU


def frequency_phase(w, r):
    return np.exp(1j*w*height(r))


class LogPanel:
    """Chebyshev–Lobatto expansion on x=log(r−2), including both finite ends."""

    def __init__(self, a, b, order):
        self.lo, self.hi = np.log(a-2), np.log(b-2)
        self.nodes = np.cos(np.pi*np.arange(order+1)/order)
        self.r = 2 + np.exp((self.lo+self.hi + self.nodes*(self.hi-self.lo))/2)
        self.order = order

    def coeff(self, values):
        c = dct(values, type=1, axis=0)/self.order
        c[[0, -1]] *= .5
        return c

    def arg(self, r):
        return (2*np.log(np.asarray(r)-2)-self.lo-self.hi)/(self.hi-self.lo)

    def derivative(self, array):
        c = ch.chebder(self.coeff(array), scl=2/(self.hi-self.lo))
        return ch.chebval(self.nodes, c)/(self.r-2)

    def dr(self, w, array):
        r = self.r
        hp = (1-2*(2/r)**2)/(1-2/r)
        return self.derivative(array) + 1j*w*hp*array

    def interpolate(self, values, r):
        return ch.chebval(self.arg(r), self.coeff(values))


def metric_fields(panel, lm, q, psi, dpsi, w=None):
    """Raw RW master and physical MP projections -> factored gauge-fixed metric components."""
    l, m = lm
    r = panel.r
    if w is None:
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


class Coupled:
    """Physical second-order fields for unit parent strain in an exterior interval."""

    def __init__(self, a, b, order=26, angle_order=12):
        self.panel = panel = LogPanel(a, b, order)
        self.angle_order = angle_order
        rows = [quadratic_projections(r,angle_order,48) for r in panel.r]
        self.coeffs = {}
        for l,m in CHANNELS:
            w = freq(m)
            ph = frequency_phase(w, panel.r)
            q = {k: np.array([row[l,m][k] for row in rows])/ph for k in FIELDS}
            psi = dpsi = None
            if l >= 2:
                psi = factored_masters(l,m,panel.r)
                psi_r = factored_masters(l,m,panel.r,derivative=1)
                hp=(1-2*(2/panel.r)**2)/(1-2/panel.r)
                dpsi = psi_r+1j*w*hp*psi
            vals = metric_fields(panel,(l,m),q,psi,dpsi)
            coeffs = []
            for val in vals:
                deriv = panel.dr(w,val)
                jets = np.array([val,deriv,panel.dr(w,deriv)]).T
                coeffs.append(panel.coeff(jets))
            self.coeffs[l,m] = coeffs

    def radial(self,l,m,r):
        ph = frequency_phase(freq(m),r)
        xi = self.panel.arg(r)
        return ph*np.array([ch.chebval(xi,c) for c in self.coeffs[l,m]])

    def second(self,r,u):
        sums = {}
        for l,m in CHANNELS:
            key = (2,0) if m else (1,1)
            metric = (odd_metric if l%2 else even_metric)(u,l,m,freq(m),self.radial(l,m,r))
            sums[key] = tuple(a+b for a,b in zip(sums[key],metric)) if key in sums else metric
        return sums

    def residuals_and_cubic(self,r):
        u,w = quadrature(self.angle_order)
        pure = tensor_coefficients(r, self.angle_order, 48)
        g = tensor_coefficients(r, self.angle_order, 48, self.second, cubic=True)
        residual = {}
        for l,m in CHANNELS:
            key = (2,0) if m else (1,1)
            residual[l,m] = project(r,u,w,g[key],l,m)
        source = project(r,u,w,-g[2,1],2,2)
        return source,residual,pure


def write_table(name,rows):
    with (DATA/name).open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    test=Coupled(2.7,6.,24)
    s,errors,_=test.residuals_and_cubic(4.)
    q=quadratic_projections(4.,12,48)
    for lm,err in errors.items():
        print(lm, {k:float(f"{abs(v)/max(abs(q[lm][k]),1e-10):.2g}")
                   for k,v in err.items() if abs(q[lm][k])>1e-8})
    print("Cubic Qtr at r=4",s["Qtr"])
