"""Second-order Schwarzschild RWZ equations on the compact coordinate y = 1-2/r.

The input expressions in data/quadratic_source_*.json were reduced from Bucciotti
et al.'s regulated tensor sources by reduce_source.wls. The published amplitude
table is loaded solely for comparison, after all radial integrations.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from pathlib import Path
import csv
import json
import re
import sys

import numpy as np
from numpy.polynomial import polynomial as P
from scipy.linalg import solve_banded
from scipy.signal import lfilter
from nollert import nollert_ratio

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
W = 0.37367168441804184 - 0.08896231568893569j
X = np.array([1.0, -1.0])
G = np.array([0.0, 0.5, -1.0, 0.5])
BETA = np.array([-1.0, 4.0, -2.0])


def wolfram_float(s):
    return float(re.sub(r"\x60[0-9.]*", "", s).replace("*^", "e"))


def complex_pair(pair):
    return complex(*(wolfram_float(s) for s in pair))


def linear_parent(n, frequency=W):
    """Minimal RW solution, Chandrasekhar-transformed to Zerilli at equal scri normalization."""
    indices = np.arange(n + 1)
    rho = -2j * frequency
    up = indices**2 + (2*rho + 2)*indices + 2*rho + 1
    diag = -(2*indices**2 + (8*rho + 2)*indices + 8*rho**2 + 4*rho + 3)
    lo = (indices + 2*rho)**2 - 4
    ratios = np.zeros(n + 1, complex)
    ratios[n] = 1 - np.sqrt(-4j * frequency / n) + (-0.75 - 4j*frequency)/n
    for j in range(n, 0, -1):
        ratios[j-1] = -lo[j]/(diag[j] + up[j]*ratios[j])
    rw = np.r_[1+0j, np.cumprod(ratios[:-1])]
    rw /= sum(rw)
    # Eq. (3.13) of arXiv:2406.14611. Finite-r term is 3 y x^2/(4+3x).
    den = np.array([7.0, -3.0])
    extra = lfilter([0., 3., -6., 3.], den, rw)
    zero_order = np.convolve([4, 0, 0] + 2j*frequency*BETA, rw)[:n+1]
    derivative = np.r_[P.polyder(rw), 0.]
    u = (extra + zero_order + 2*np.convolve(G, derivative)[:n+1])/(4 + 2j*frequency)
    return u


def source_series(ell, m, parent, other=None, cfg=None):
    """Combine the four rational terms before removing their cancelling endpoint poles."""
    n = len(parent) - 6
    if cfg is None:
        cfg = json.loads((DATA / f"quadratic_source_{ell}{m}.json").read_text())
    if other is None:
        other = parent if m else np.conjugate(parent)
    terms = np.zeros(n+1, complex)
    lost_horizon = np.zeros(2, complex)
    for c, v, w in zip(cfg['coeffs'],
                       [parent, parent, P.polyder(parent), P.polyder(parent)],
                       [other, P.polyder(other), other, P.polyder(other)]):
        num = np.array([complex_pair(z) for z in c['num']])
        den = np.array([complex_pair(z) for z in c['den']])
        scale = np.max(abs(den))
        num, den = num/scale, den/scale
        horizon_order = np.flatnonzero(den != 0)[0]
        den = den[horizon_order:]
        scri_order = (3 if '(-1 + y)^3' in c['poles'] else
                      1 if '(-1 + y)' in c['poles'] else 0)
        smooth, rem = P.polydiv(den, P.polypow(X, scri_order))
        if np.max(abs(rem)) > 1e-12:
            raise ArithmeticError("scri pole removal lost precision")
        weights = np.trim_zeros(smooth, 'b')
        numerator = P.polymul(num, P.polypow(X, 3 - scri_order))
        combined = np.convolve(v, w)[:n+3]
        coeff = lfilter(numerator, weights, combined)
        if horizon_order:
            lost_horizon[2-horizon_order:] += coeff[:horizon_order]
        terms += coeff[horizon_order:horizon_order+n+1]
    # All three inverse factors 1/(1-y) can be undone by tail summation
    # because the fully assembled numerator has a third-order zero at scri.
    scri_defects = []
    for _ in range(3):
        scri_defects.append(abs(sum(terms)))
        terms = -np.r_[np.cumsum(terms[:0:-1])[::-1], 0.0]
    return terms, cfg, np.max(abs(lost_horizon)), max(scri_defects)


def radial_coefficients(ell, omega):
    """Polynomial coefficients A U''+B U'+C U = D F, prime = d/dy."""
    lam = (ell-1)*(ell+2)/2
    if ell % 2:
        den = np.array([1.])
        pot = P.polyadd(ell*(ell+1)/2, -1.5*X)
    else:
        den = P.polypow(P.polyadd(lam, 1.5*X), 2)
        coeffs = [lam**2*(lam+1), 1.5*lam**2, 2.25*lam, 9/8]
        pot = P.Polynomial(coeffs)(P.Polynomial(X)).coef
    a = P.polymul(den, G)
    b = P.polymul(den, P.polyadd(P.polyder(G), 2j*omega*BETA))
    c = P.polysub(P.polymul(den, P.polyadd(4j*omega*X, 8*omega**2*P.polyadd(1,X))), pot)
    return a,b,c,den


def forced_master(ell, omega, source, n, side):
    """Direct band solve in horizon Taylor coefficients with lateral minimal tail."""
    a,b,c,den = radial_coefficients(ell, omega)
    lower = max(len(a)-3, len(b)-2, len(c)-1)
    mat = np.zeros((lower+2, n+1), complex)
    for d, coef in enumerate([c,b,a]):
        for k, ck in enumerate(coef):
            if ck == 0:
                continue
            off = d-k                         # column = row + off
            js = np.arange(max(off,d), min(n, n+off)+1)
            cj = (js*(js-1) if d==2 else js if d==1 else 1.)
            mat[1-off, js] += ck*cj
    tail, _ = nollert_ratio(a,b,c,omega,n,side)
    extra = (a[1]*(n+1)*n + b[0]*(n+1)) * tail
    mat[1,n] += extra
    rhs = np.convolve(den, source)[:n+1]
    if len(rhs) < n+1:
        rhs = np.pad(rhs, (0,n+1-len(rhs)))
    return solve_banded((lower,1), mat, rhs), tail


def scri_limit(u, point=.99, order=12):
    """Taylor-Abel extrapolation suppresses the oscillatory finite-n cutoff on the cut."""
    der = u.copy()
    total = P.polyval(point, der)
    fac=1.
    for k in range(1, order+1):
        der=P.polyder(der)
        fac *= (1-point)/k
        total += fac*P.polyval(point,der)
    return total


def main():
    depths = [120,240,480,900,1600,2500,4000,6400,12000]
    parent = linear_parent(2750)
    print("parent",sum(parent),parent[0], flush=True)
    conv=[]; profiles=[]
    for l,m in ((4,4),(2,0),(3,0),(4,0)):
        src, cfg, horizon_defect, scri_defect = source_series(l,m,parent)
        tt0, tt1 = map(complex_pair,(cfg["tt0"],cfg["tt1"]))
        omega = (2*W if m else W-np.conjugate(W))
        for n in depths:
            plus, _ = forced_master(l,omega,src,n,1)
            minus = plus if m else forced_master(l,omega,src,n,-1)[0]
            mid=(plus+minus)/2
            ap = (sum(plus) if m else scri_limit(plus))
            am = (sum(minus) if m else scri_limit(minus))
            avg = (ap+am)/2
            checks = [abs(scri_limit(mid,pt,k)-avg) for pt,k in ((.98,16),(.985,8),(.99,18))]
            strain = tt0+tt1*avg
            print(l,m,n,strain,max(checks),abs(ap-am),max(horizon_defect,scri_defect),flush=True)
            conv.append(dict(l=l,m=m,N=n,master_re=avg.real,master_im=avg.imag,
                      ratio_re=strain.real,ratio_im=strain.imag,ratio_abs=abs(strain),ratio_phase=np.angle(strain),
                      plus_re=ap.real,plus_im=ap.imag,minus_re=am.real,minus_im=am.imag,
                      extraction_spread=max(checks),cancel_horizon=horizon_defect,cancel_scri=scri_defect))
        for y in np.linspace(0.,1.,151):
            u=P.polyval(y,parent)
            v=avg if y==1 else P.polyval(y,mid)
            profiles.append(dict(l=l,m=m,y=y,parent_re=u.real,parent_im=u.imag,master_re=v.real,master_im=v.imag))
        np.savez_compressed(DATA/f"quadratic_master_{l}{m}.npz",parent=parent,plus=plus,minus=minus,
                            average=mid,source=src,tt0=tt0,tt1=tt1,omega=omega)
    for filename,rows in [('quadratic_convergence.csv',conv),('quadratic_profiles.csv',profiles)]:
        with (DATA/filename).open('w',newline='',encoding='utf-8') as f:
            out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)


if __name__ == '__main__':
    main()
