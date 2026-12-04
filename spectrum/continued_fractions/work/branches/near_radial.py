"""Independent stable radial recurrence in x=(omega-chi*m/2)/epsilon.

Leaver's 2M=1 frequency is 2*omega in these recurrence coefficients.
The sign of the Nollert square root always approaches from Re(omega)>0.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
from functools import lru_cache
from scipy.linalg.lapack import zgtsv
from scipy.optimize import root
from angular_check import angular, delta_value


def coefficients(chi, eps, m, x, A):
    s = -2
    w = chi*m/2 + eps*x
    c0 = 1-s - 2j*w - 2j*x
    c1 = -4 + 4j*w*(2+eps) + 4j*x
    c2 = s+3 - 6j*w - 2j*x
    c3 = (w*w*(16+8*eps-chi*chi) - 2*chi*m*w - s-1
          + 2j*w*(2+eps) - A +(8*w+2j)*x)
    c4 = s+1 - 8*w*w - 2j*w*(2*s+3) - (8*w+2j)*x
    return w,c0,c1,c2,c3,c4


@lru_cache(maxsize=100)
def right_index(inv, depth):
    return np.arange(inv+1,depth+1,dtype=float)


def leaver(chi, eps, m, x, A, inv, depth):
    w,c0,c1,c2,c3,c4 = coefficients(chi, eps, m, x, A)
    # This form analytically continues the Re(omega)>0 radiation condition
    # across the negative imaginary axis without changing square-root sides.
    u = 1j*np.sqrt(4j*eps*w) if m==0 else -np.sqrt(-4j*eps*w)
    v = (u*u + c2-c0-3.5)/2
    ratio = 1 + u/np.sqrt(depth) + v/depth
    # LAPACK eliminates all rows to the right in compiled, pivoted arithmetic.
    j = right_index(inv,depth)
    a = (j+1)*(j+c0)
    b = j*(-2*j+c1+2)+c3
    g = j*(j+c2-3)+c4-c2+2
    b[-1] += a[-1]*ratio
    rhs = np.zeros(len(j),dtype=complex)
    rhs[0] = -g[0]
    _,_,_,sol,info=zgtsv(g[1:],b,a[:-1],rhs,overwrite_dl=1,overwrite_d=1,
                         overwrite_du=1,overwrite_b=1)
    if info: return complex(np.inf,np.inf)
    ratio=sol[0]
    left = 0j
    for j in range(inv):
        a = (j+1)*(j+c0)
        b = j*(-2*j+c1+2)+c3
        g = j*(j+c2-3)+c4-c2+2
        left = -a/(b+g*left)
    a = (inv+1)*(inv+c0)
    b = inv*(-2*inv+c1+2)+c3
    g = inv*(inv+c2-3)+c4-c2+2
    return b + a*ratio + g*left


def solve_x(ell,m,k,chi,eps,x0,depth,inversion=None):
    if inversion is None:
        inversion=k
    def fun(vec):
        x = complex(vec[0], vec[1])
        A = angular(ell,m,chi*(chi*m/2 + eps*x),upper=max(ell+7,12))
        f = leaver(chi,eps,m,x,A,inversion,depth)
        return [f.real, f.imag]
    res = root(fun, (x0.real,x0.imag), tol=2e-11)
    x = complex(*res.x)
    A = angular(ell,m,chi*(chi*m/2 + eps*x),upper=max(ell+7,12))
    err = abs(leaver(chi,eps,m,x,A,inversion,depth))
    return x, A, err


def seed(ell,m,k):
    _, delta = delta_value(ell,m)
    return -(delta+1j*(k+.5))/2


if __name__ == '__main__':
    for ell,m,k,chi,want in [(2,2,0,0.,.373672-.08896j),
                              (2,2,1,0.,.346711-.273915j),
                              (2,2,0,.9,.6716-.0649j)]:
        eps=np.sqrt((1-chi)*(1+chi))
        x,A,err = solve_x(ell,m,k,chi,eps,(want-chi*m/2)/eps,300)
        print(ell,m,k,chi,chi*m/2+eps*x,A,err)
    chi=.99999
    eps=np.sqrt((1-chi)*(1+chi))
    for ell,m in [(2,1),(2,2),(3,2),(4,2),(4,3),(5,2),(5,4),(6,4),(6,2),(2,0)]:
        for k in range(4):
            x0=seed(ell,m,k)
            if m == 0: x0 += 1e-4
            x,A,err=solve_x(ell,m,k,chi,eps,x0,2400)
            xd,_,ed=solve_x(ell,m,k,chi,eps,x,8200)
            print(ell,m,k,'x0',x0,'x',x,'doubled',abs(x-xd),'resid',err,ed)
