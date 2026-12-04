"""Approximate the off-cut transfer by a polynomial of causal impulse moments.

For a single time harmonic whose panel ratio is z, let y_j=y_0 z^j be its
weighted panel integrals. The full analytic Laplace sum is y_0 Z/(Z-z),
Z=exp(s*h). A polynomial P matches that kernel on known QNMs and
approximates it on z in [0,1] (the continuous spectrum). The estimator
sum P_j y_j observes the real time series only.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
from functools import lru_cache

import numpy as np
from numpy.polynomial import Chebyshev, Polynomial
from scipy import linalg
from scipy.integrate import newton_cotes
from threadpoolctl import threadpool_limits

from evolution_td import RWZGrid
from evolution_td_cut import DATA, integrate_prompt, write
from evolution_td_impulse_cubic import physical
from ringdown_fit import spectrum


@lru_cache(None)
def kernel(ell,s,lag,d,q,shift):
    target=np.exp(s*lag)
    roots=np.exp(-1j*np.array(spectrum(ell,5)[:q])*lag)
    roots=np.r_[roots,roots.conjugate()]
    # F(z)=prod(z-z_j) T_d(2z-1), with optional zero at 0 to enforce the
    # prompt/highly damped limit exactly. Evaluate F(Z) in factored form.
    if shift:
        roots=np.r_[roots,np.zeros(shift)]
    cheb=Chebyshev.basis(d,domain=[0.,1.])
    fac=Polynomial.fromroots(roots) if len(roots) else Polynomial([1.])
    f=(fac*cheb.convert(kind=Polynomial)).coef
    norm=np.prod(target-roots)*cheb(target)
    # Synthetic division of F(z)-F(Z) by z-Z.
    div=np.empty(len(f)-1,np.clongdouble)
    div[-1]=f[-1]
    for j in range(len(div)-2,-1,-1):
        div[j]=f[j+1]+target*div[j+1]
    coef=target*div/norm
    x=np.linspace(0.,1.,801)
    rem=target/(target-x)*fac(x)*cheb(x)/norm
    return coef,np.max(abs(rem)),np.sum(abs(coef))


@lru_cache(None)
def smooth_kernel(ell,s,lag,degree,count,eps):
    """Constrained Tikhonov polynomial, minimizing error on the cut and weight norm."""
    target=np.exp(s*lag)
    poles=np.exp(-1j*np.array(spectrum(ell,5)[:count])*lag)
    poles=np.r_[poles,poles.conjugate()]
    ex=np.arange(degree+1)
    con=poles[:,None]**ex
    u,d,vh=linalg.svd(con,full_matrices=True)
    rank=len(d)
    fitting=target/(target-poles)
    initial=vh[:rank].conj().T@((u.conj().T@fitting)/d)
    hidden=vh[rank:].conj().T
    x=.5*(1-np.cos(np.linspace(0,np.pi,301)))
    a=x[:,None]**ex
    rhs=target/(target-x)-a@initial
    # The particular interpolant is perpendicular to the constraint nullspace.
    u1,d1,vh1=linalg.svd(a@hidden,full_matrices=False)
    coeff=initial+hidden@(vh1.conj().T@((d1/(d1**2+float(eps)**2))*(u1.conj().T@rhs)))
    err=np.max(abs(a@coeff-target/(target-x)))
    return coeff,err,np.sum(abs(coeff)),np.max(abs(con@coeff-fitting))


def run(source,n,regularized=False):
    ell,s,shape,contact,fac=physical(source,n)
    grid=RWZGrid(n,ell)
    t=np.arange(0.,200.001,1/32)
    y=grid.evolve(t,initial=(0.,-shape/grid.mass))
    rows=[]
    for lag in (1.,2.,3.,4.,5.):
        m=round(lag*32)
        w=newton_cotes(8,equal=1)[0]/32
        q=np.zeros(m+1)
        for j in range(0,m,8):
            q[j:j+9]+=w
        q=q*np.exp(-s*t[:m+1])
        for split in (0,2,4,8,12,16):
            start=round(split*32)
            prompt=0j if not start else integrate_prompt(t[:start+1],
                         (y[:start+1]*np.exp(-s*t[:start+1]))[:,None],1)[0]
            panels=np.lib.stride_tricks.sliding_window_view(y[start:],m+1)[::m]@q
            if regularized:
                for deg in (16,24,32,40,48):
                    for count in (2,3,4,5):
                        for eps in (1e-4,1e-6,1e-8,1e-10):
                            if deg+1>len(panels):
                                continue
                            coef,err,gain,perr=smooth_kernel(ell,s,lag,deg,count,eps)
                            value=prompt+np.exp(-s*split)*(coef@panels[:len(coef)])
                            z=contact+fac*value
                            rows.append(dict(source=source,N=n,t_start=split,t_end=split+lag*len(coef),
                                             h=lag,degree=deg,qnm_pairs=count,ridge=eps,
                                             z_re=float(z.real),z_im=float(z.imag),kernel_cut_error=err,
                                             kernel_pole_error=perr,sum_abs_weights=float(gain),
                                             observation_roundoff_gain=float(gain*abs(np.exp(-s*split)*fac))))
                continue
            for d in (2,4,6,8,10,12,14,16):
                for count in (1,2,3,4,5):
                    for zeros in (0,2):
                        coef,err,gain=kernel(ell,s,lag,d,count,zeros)
                        if len(coef)>len(panels):
                            continue
                        value=prompt+np.exp(-s*split)*sum(coef*panels[:len(coef)])
                        z=contact+fac*value
                        rows.append(dict(source=source,N=n,t_start=split,t_end=split+lag*len(coef),
                                         h=lag,cut_degree=d,qnm_pairs=count,prompt_zeros=zeros,
                                         z_re=float(z.real),z_im=float(z.imag),kernel_cut_error=err,
                                         sum_abs_weights=float(gain),
                                         observation_roundoff_gain=float(gain*abs(np.exp(-s*split)*fac))))
    return rows


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sources",nargs="+")
    cli.add_argument("--orders",nargs="+",type=int,default=[64,96])
    cli.add_argument("--tag",default="checks")
    cli.add_argument("--regularized",action="store_true")
    opts=cli.parse_args()
    with threadpool_limits(1):
        out=[]
        for source in opts.sources:
            for n in opts.orders:
                out.extend(run(source,n,opts.regularized))
        write(f"linear_td_impulse_cubic_moments_{opts.tag}.csv",out)
