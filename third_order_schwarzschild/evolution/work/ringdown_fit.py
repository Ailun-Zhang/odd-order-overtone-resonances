"""Time shifts, independently fixed Schwarzschild tones and complex strain fits."""
from functools import lru_cache
import numpy as np
from numpy.polynomial import Chebyshev, Polynomial
from scipy import optimize, linalg
from evolution_td import RWZGrid


def cf_residual(w, ell, n, depth=700):
    j = np.arange(depth+1)
    rho = -2j*w
    a = (j+1)*(j+2*rho+1)
    b = -(2*j*j+(8*rho+2)*j+8*rho*rho+4*rho+ell*(ell+1)-3)
    g = (j+2*rho)**2-4
    frac = 1-np.sqrt(-4j*w/depth)+(-.75-4j*w)/depth
    for k in range(depth,n,-1):
        frac = -g[k]/(b[k]+a[k]*frac)
    left = b[0]
    for k in range(1,n+1):
        left = b[k]-g[k]*a[k-1]/left
    return left+a[n]*frac


@lru_cache(None)
def spectrum(ell, count=5):
    generator = RWZGrid(48,ell).generator
    guesses = 1j*linalg.eigvals(generator)
    poles = []
    for n in range(count):
        damping = .19*(n+.5)
        freq = (ell+.5)/np.sqrt(27)-.12*2/ell-.02*n*(2/ell)
        guess = min((z for z in guesses if z.real>.08 and z.imag<0),
                    key=lambda z: abs(z-(freq-1j*damping)))
        if n>=3:
            guess = 2*poles[-1]-poles[-2]
        def residual(v):
            f = cf_residual(v[0]+1j*v[1],ell,n)
            return [f.real,f.imag]
        sol = optimize.root(residual,[guess.real,guess.imag],tol=1e-11)
        w = complex(*sol.x)
        if np.linalg.norm(sol.fun)>1e-9 or any(abs(w-z)<1e-6 for z in poles):
            raise ArithmeticError(f"unresolved continued-fraction root {ell=} {n=}")
        poles.append(w)
    return tuple(poles)


def temporal_filter(t,y,w,degree,lag):
    """Suppress negative-real Laplace spectrum using only actual future samples.

    T_d(2 exp(s lag)-1) is bounded by one on every decaying, nonoscillatory
    exponential. Normalize at the requested drive. A linear QNM retains
    its frequency and acquires its own filter gain.
    """
    if degree==0:
        return t,y
    jump = round(lag/(t[1]-t[0]))
    if jump<1 or not np.isclose(jump*(t[1]-t[0]),lag):
        raise ValueError("Filter lag must be on the time grid")
    poly = Chebyshev.basis(degree,domain=[0,1]).convert(kind=Polynomial)
    length = len(t)-degree*jump
    if length<1:
        raise ValueError("The record is too short for this filter")
    coeff = poly.coef / Chebyshev.basis(degree,domain=[0,1])(np.exp(-1j*w*lag))
    value = sum(c*y[j*jump:j*jump+length] for j,c in enumerate(coeff))
    return t[:length],value


def fit(t,y,w,ell,start,length,count,regular=True):
    """Fit both senses of the homogeneous spectrum and the complex drive.

    Columns are centered at the fit start and individually normalized. 'amp'
    is the coefficient of exp(-i w tau) referred to the original tau=0.
    The near-overtone divided difference is evaluated with expm1.
    """
    use = (t>=start-1e-10)&(t<=start+length+1e-10)
    t0 = t[use][0]
    u, d = t[use]-t0, y[use]
    linear = np.array(spectrum(ell)[:count])
    freqs = np.r_[linear,-linear.conj()]
    basis = np.exp(-1j*u[:,None]*freqs)
    j = np.argmin(abs(w-linear))
    det = w-linear[j]
    if regular:
        target = basis[:,j]*np.expm1(-1j*det*u)/det
    else:
        target = np.exp(-1j*w*u)
    design = np.c_[basis, target]
    scale = np.linalg.norm(design,axis=0)
    a,_,rank,sv = linalg.lstsq(design/scale,d,cond=1e-13,lapack_driver="gelsd")
    coeff = a/scale
    amp = coeff[-1]*np.exp(1j*w*t0)/(det if regular else 1)
    rel = np.linalg.norm(design@coeff-d)/np.linalg.norm(d)
    # Time-local strain error mapped linearly into the tau=0 coefficient.
    sensitivity = np.linalg.norm(linalg.pinv(design/scale)[-1])/scale[-1]
    sensitivity *= abs(np.exp(1j*w*t0)/(det if regular else 1))
    return dict(C=amp,rel_residual=rel,condition=sv[0]/sv[-1],rank=rank,
                leverage_C=sensitivity,window_samples=len(u))
