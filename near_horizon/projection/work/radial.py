'Horizon-unit one-connection Teukolsky modes to first order, on scalar and Ward y.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import sys
sys.dont_write_bytecode = True
from pathlib import Path
from dataclasses import dataclass
import numpy as np
from scipy import linalg, special, integrate

WORK = Path(__file__).resolve().parent
TRACKS = WORK.parents[1]
SCALAR_KERR_DIR = (_RELEASE_ROOT / 'pair_and_models/scalar_kerr')/"work"
WARD_DIR = (_RELEASE_ROOT / 'near_horizon/ward')/"work"
sys.path[:0] = [str(SCALAR_KERR_DIR/"matching"), str(SCALAR_KERR_DIR/"solver"), str(WARD_DIR)]
from leading_cycle import MatchedScalar
from spectrum import angular_matrices


def angular(s, size=24):
    if s == -2:
        return angular_matrices(size)
    ell = np.arange(2, 3 + size, dtype=float)
    j = ell[1:]
    off = np.sqrt((j*j - 4)/(4*j*j-1))
    mu = np.diag(off, 1) + np.diag(off, -1)
    return np.diag(ell[:-1]*(ell[:-1]+1)), mu[:-1,:-1], (mu@mu)[:-1,:-1]


def eig(s, c, size=24):
    free, mu, mu2 = angular(s, size)
    vals, vecs = linalg.eig(free + 2*s*c*mu - c*c*mu2)
    idx = np.argmin(vals.real)
    v = vecs[:,idx]
    v /= np.sqrt(v@v)
    v *= np.sign(v[0].real)
    return vals[idx], v


@dataclass
class Rung:
    s: int
    n: int
    m = 2

    def __post_init__(self):
        s, n, m = self.s, self.n, self.m
        free, mu, mu2 = angular(s)
        ev, vec = linalg.eigh(free + 2*s*mu - mu2)
        v = vec[:,0]
        self.ap = v@(2*s*mu-2*mu2)@v
        delta = np.sqrt(7*m*m/4-(s+.5)**2-ev[0])
        self.delta, self.p = delta, .5-1j*delta
        self.eta = 1-((7*m-self.ap)/2 + m*(s*s+m*m)/(-.25-delta**2))/(2*delta)
        w = self.p+n
        self.h = w+1j*m            # i nu
        self.dh = self.eta*w
        self.dw = -1j*w/2
        a = self.a = s-self.p+1j*m
        b0, b1 = 1-s-self.h, 2*(1-s)-2j*m
        c0 = -a*(a-1+b1)
        self.k = -c0/b0-a if n else 0j
        self.log = (2-self.eta)*w
        self.lin = -(1+self.k)*(-2j*m*a + 1j*(4*s-2)*m)/(2*a+b1)
        dc = 1j*(4*s-2)*(self.dw+m/2)-(self.ap-m)*self.dw
        self.rat = (self.dh*(a+self.k)-dc)/b0-self.lin-self.log

    def leading_and_tangent(self, y):
        z = 1+y
        u = y/z
        poly = 1+self.k*u
        return z**self.a*poly, z**self.a*(self.log*np.log1p(y)*poly+self.lin*y+self.rat*u)

    def ode_coeff(self, eps, h):
        s, m = self.s, self.m
        rp, chi = 1+eps, np.sqrt((1-eps)*(1+eps))
        omega = (m*chi-1j*eps*h)/(2*rp)
        c = chi*omega
        sep = eig(s,c)[0]+c*c-2*m*c
        return omega, (1-s-h, 2*(1-s)-4j*omega*rp, -4j*eps*omega,
                       -2*s+1j*(4*s-2)*omega*rp-sep, 2j*eps*(4*s-2)*omega)


def horizon_coeff(coeff, order=34):
    b0,b1,b2,c0,c1 = coeff
    arr = [1.+0j]
    for j in range(order):
        last = arr[j-1] if j else 0.
        arr.append(-((j*(j-1+b1)+c0)*arr[j]+((j-1)*b2+c1)*last)/((j+1)*(j+b0)))
    return np.array(arr)


def integrate_mode(coeff, ymax):
    b0,b1,b2,c0,c1 = coeff
    arr = horizon_coeff(coeff)
    a = .07
    val = np.polynomial.polynomial.polyval
    initial = [val(a,arr), val(a,np.polynomial.polynomial.polyder(arr))]
    def rhs(y,v):
        return v[1], -((b0+y*(b1+y*b2))*v[1]+(c0+c1*y)*v[0])/(y*(1+y))
    sol = integrate.solve_ivp(rhs,(a,max(a*1.01,ymax)),initial,dense_output=True,
                              rtol=6.e-13,atol=2.e-15,method="DOP853")
    if not sol.success:
        raise ArithmeticError(sol.message)
    def mode(y):
        y = np.atleast_1d(y)
        ans = np.empty(y.shape,complex)
        mask = y <= a
        ans[mask] = val(y[mask],arr)
        if np.any(~mask):
            ans[~mask] = sol.sol(y[~mask])[0]
        return ans
    return mode


def polar_integrals(w0,w1,spin):
    mu, wt = special.roots_legendre(72)
    ell = np.arange(2,26)
    norm = np.sqrt((2*ell+1)/2)*np.exp((special.gammaln(ell-1)-special.gammaln(ell+3))/2)
    basis = norm[:,None]*special.lpmv(2,ell[:,None],mu)
    a0 = eig(0,spin*w0)[1]@basis
    a1 = eig(0,spin*w1)[1]@basis
    integrand = 3/(2*np.pi)*wt*a1*a0*a0*a0.conj()
    return integrand.sum(), integrand@(mu*mu)
