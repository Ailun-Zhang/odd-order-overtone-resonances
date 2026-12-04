"""Coupled Kerr Teukolsky continued fractions in M=1 units, spin weight -2.

Compile fractions.c with a C99 compiler, e.g.
  gcc -O3 -std=c99 -shared -fPIC fractions.c -o fractions.so -lm
or on Windows with MinGW, gcc -O3 -std=c99 -shared -static-libgcc fractions.c -o fractions.dll.
The C implementation performs scalar arithmetic only and has no NumPy ABI dependency.
"""
from __future__ import annotations

import ctypes as ct
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import root


SPIN = -2
_lib = ct.CDLL(str(Path(__file__).with_name("fractions.dll" if sys.platform == "win32" else "fractions.so")))
_double, _int, _ptr = ct.c_double, ct.c_int, ct.POINTER(ct.c_double)
_lib.radial.argtypes = [_double]*6 + [_int]*3 + [_ptr]
_lib.radial.restype = None
_lib.angular_cf.argtypes = [_double]*4 + [_int]*3 + [_ptr]
_lib.angular_cf.restype = None
_out_type = _double*2


def epsilon(chi):
    return math.sqrt((1.0-chi)*(1.0+chi))


def default_depth(eps):
    return max(280, math.ceil(90/eps**0.60))


def residual(omega, A, chi, m, rinv, N, *, eps=None):
    """Unscaled radial residual beta_i+alpha_i a_(i+1)/a_i+gamma_i a_(i-1)/a_i."""
    out = _out_type()
    _lib.radial(omega.real, omega.imag, A.real, A.imag, chi, epsilon(chi) if eps is None else eps,
                int(m), int(rinv), int(N), out)
    return complex(*out)


def angular_residual(c, A, m, inversion, depth=52):
    out = _out_type()
    _lib.angular_cf(c.real, c.imag, A.real, A.imag, int(m), int(inversion), int(depth), out)
    return complex(*out)


@lru_cache(None)
def angular_basis(m, lmax):
    start = max(abs(SPIN), abs(m))
    ell = np.arange(start, lmax+1, dtype=float)
    x = np.diag(-SPIN*m/(ell*(ell+1.0)))
    upper = ell[1:]
    k = np.sqrt(((upper**2-m**2)*(upper**2-SPIN**2))/(4*upper**2-1))/upper
    x += np.diag(k, 1)+np.diag(k, -1)
    return np.diag(ell*(ell+1)-SPIN*(SPIN+1)), x, x@x


def angular_seed(l, m, c):
    """Independent spherical spectral seed. The actual eigencondition uses the CF."""
    d, x, x2 = angular_basis(m, l+12)
    vals = np.linalg.eigvals(d+2*SPIN*c*x-c*c*x2)
    return complex(vals[np.argsort(vals.real)[l-max(abs(SPIN), abs(m))]])


def angular(l, m, c, A_guess=None, depth=52):
    a = angular_seed(l, m, c) if A_guess is None else complex(A_guess)
    i = l-max(abs(m), abs(SPIN))
    for _ in range(14):
        f = angular_residual(c, a, m, i, depth)
        if abs(f) < 2e-14 * (1+abs(a)):
            return a
        h = 2e-6 * (1+abs(a))
        g = (angular_residual(c, a+h, m, i, depth)-angular_residual(c, a-h, m, i, depth))/(2*h)
        delta = f/g
        a -= delta
        if abs(delta) < 3e-15*(1+abs(a)):
            return a
    raise ArithmeticError(f"Angular CF did not converge for l={l}, m={m}, c={c}")


def solve(l, m, n, chi, w_guess, A_guess=None, N=None, ainv=None, rinv=None, *, eps=None):
    """Return the root pair (omega,A), satisfying both complex fractions.

    n gives the default radial inversion; a positive seed determines the ancestry.
    eps optionally supplies the horizon parameter directly for extremely near-extremal tests.
    """
    eps = epsilon(chi) if eps is None else eps
    N = default_depth(eps) if N is None else int(N)
    ainv = l-max(abs(m), abs(SPIN)) if ainv is None else ainv
    rinv = n if rinv is None else rinv
    w0 = complex(w_guess)
    a0 = angular_seed(l,m,chi*w0) if A_guess is None else complex(A_guess)
    # At very small eps, local frequency offsets (scaled in near-horizon units)
    # keep MINPACK's finite differences accurate even when Re omega stays O(1).
    scale = min(1., max(eps, abs(w0-.5*m), abs(w0.imag)))
    def fun(y):
        w = w0+scale*complex(y[0],y[1])
        a = a0+complex(y[2],y[3])
        r = residual(w,a,chi,m,rinv,N,eps=eps)
        t = angular_residual(chi*w,a,m,ainv)
        return np.array([r.real,r.imag,t.real,t.imag])
    f0 = fun(np.zeros(4))
    if np.max(np.abs(f0)) < 1e-13:
        return w0, a0
    def jac(y):
        # The two fractions are complex-analytic off their poles. Central real
        # differences give both columns for each complex variable by Cauchy-Riemann.
        h=8e-6
        columns=[]
        for j,step in [(0,h),(2,2*h)]:
            z=y.copy()
            v=y.copy()
            z[j]+=step
            v[j]-=step
            g=(fun(z)-fun(v))/(2*step)
            columns.extend([g, np.array([-g[1],g[0],-g[3],g[2]])])
        return np.stack(columns,axis=1)
    sol = root(fun,np.zeros(4),jac=jac,tol=2e-12,options={"maxfev":120})
    y = sol.x
    w = w0+scale*complex(y[0],y[1])
    a = a0+complex(y[2],y[3])
    if not np.all(np.isfinite(sol.fun)):
        raise ArithmeticError(f"Nonfinite fraction at chi={chi}, ({l},{m},{n})")
    if np.max(np.abs(sol.fun)) > 1e-9:
        # A deeply damped root can have a very large raw radial CF in an
        # ill-conditioned inversion. Judge the remaining frequency correction.
        try:
            corr = np.linalg.solve(jac(y), sol.fun)
        except np.linalg.LinAlgError:
            corr = np.full(4, np.inf)
        if (np.linalg.norm(corr[:2])*scale>2e-11*(1+abs(w)) or
                np.linalg.norm(corr[2:])>2e-9*(1+abs(a))):
            raise ArithmeticError(f"Root failure at chi={chi}, ({l},{m},{n}), guess={w0}, best={w}, residual={sol.fun}")
    return w, a
