"""Infer off-cut driven amplitudes from real causal impulses at Schwarzschild scri.

The nonlinear field starts at zero and the impulse jumps its velocity by
-R/mass. Propagate freely thereafter. The known drive pole enters only the
Laplace evaluation of the measured trace; reference amplitudes do not enter
the fitting design or the blind held-out selection.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
from functools import lru_cache

import mpmath as mp
import numpy as np
from scipy.fft import dct
from scipy.special import roots_genlaguerre, gamma
from threadpoolctl import threadpool_limits

from causal_fit import manufactured
from evolution_td import RWZGrid
from evolution_td_cut import DATA, integrate_prompt, write
from quadratic_td_sources import rhs_and_observable, driving_frequency
from ringdown_fit import spectrum


@lru_cache(None)
def tail_transfers(s, scale, kmax):
    """T*exp(sT)*E_1(sT) and upward integer-order recurrence at 50 digits.

    The principal E1 is analytic off the negative real s axis, reached
    from Re(s)>0 along the side carrying Im(s). Check independently with
    a real positive-lambda Gauss-Laguerre quadrature of the smooth density.
    """
    with mp.workdps(50):
        z=mp.mpc(s)*scale
        val=scale*mp.exp(z)*mp.e1(z)
        out=[]
        for k in range(1,kmax+1):
            out.append(complex(val))
            val=(scale-z*val)/k
    out=np.array(out)
    for k in range(1,kmax+1):
        x,weight=roots_genlaguerre(128,k-1)
        approx=np.sum(weight/(s+x/scale))/gamma(k)
        if abs(approx-out[k-1])>1e-9:
            raise ArithmeticError("Complex Laplace continuation failed its real density check")
    return out


def physical(source, order):
    if source=="manufactured":
        view=manufactured(RWZGrid(order,2).sigma)
    elif source=="quadratic44":
        x=RWZGrid(order,4).sigma
        r,contact,factor=rhs_and_observable(4,4,x)
        return 4, -1j*driving_frequency(4), r, contact, factor
    else:
        with np.load(DATA/source) as data:
            view=dict(data)
    ell=int(view["ell"])
    grid=RWZGrid(order,ell)
    data=np.asarray(view["R"])
    c=dct(data,type=1)/(len(data)-1)
    c[[0,-1]]*=.5
    r=np.polynomial.chebyshev.chebval(1-2*grid.sigma,c)
    fac=np.sqrt((ell-1)*ell*(ell+1)*(ell+2))/2
    return ell,-1j*complex(view["w"]),r,fac*complex(view["contact"]),fac


@lru_cache(maxsize=256)
def basis(u_stop, rates, scale, power, terms, count, s):
    # Samples after the prompt start lie on the same physical .25M grid.
    u=np.arange(0.,u_stop+.001,.25)
    poles=np.array(rates[:count]); poles=np.r_[poles,poles.conjugate()]
    k=np.arange(power,power+terms)
    mat=np.column_stack((np.exp(u[:,None]*poles),(scale/(scale+u[:,None]))**k))
    transfer=np.r_[1/(s-poles),tail_transfers(s,scale,k[-1])[k-1]]
    return mat,transfer


def analyze(source,n):
    ell,s,shape,contact,fac=physical(source,n)
    grid=RWZGrid(n,ell)
    tfine=np.arange(0.,24+.00001,1./32)
    times=np.r_[tfine,np.arange(24.25,400.001,.25)]
    h=grid.evolve(times,initial=(0.,-shape/grid.mass))
    name=source.removesuffix(".npz")
    np.savez_compressed(DATA/f"linear_td_impulse_cubic_{name}_evo{n}.npz",times=times,
                        impulse_master=h,contact_strain=contact,master_to_strain=fac,s=s,ell=ell)
    coarse=np.isclose(times*4,np.round(times*4),atol=1e-12)
    t=times[coarse]
    trace=h[coarse]
    rates=tuple(-1j*np.array(spectrum(ell,5)))
    rows=[]
    for split in (4,8,12,16,20,24):
        early=times<=split
        w=h[early,None]*np.exp(-s*times[early,None])
        prompt=integrate_prompt(times[early],w,1)[0]
        qerr=abs(prompt-integrate_prompt(times[early],w,2)[0])
        use=t>=split
        u=t[use]-split
        y=trace[use]
        for scale in (8.,16.,28.,48.):
            for power in (2,ell+1):
                for terms in (5,8,11):
                    for q in (3,5):
                        m,tr=basis(400-split,rates,scale,power,terms,q,s)
                        train=u<=220-split
                        weight=(1+u/(30+split))**min(power,4)
                        a=m[train]*weight[train,None]
                        col=np.linalg.norm(a,axis=0)
                        coeff,_,rank,sv=np.linalg.lstsq(a/col,y[train]*weight[train],rcond=1e-12)
                        coeff/=col
                        model=m@coeff
                        transfer=prompt+np.exp(-s*split)*(tr@coeff)
                        z=contact+fac*transfer
                        err=abs(model-y)/max(abs(trace))
                        rows.append(dict(source=source,evolution_N=n,ell=ell,t_start=split,
                                         t_train_end=220,t_test_end=400,tail_scale=scale,
                                         leading_power=power,tail_terms=terms,qnm_pairs=q,
                                         z_re=z.real,z_im=z.imag,
                                         train_max_err_over_peak=err[train].max(),
                                         test_max_err_over_peak=err[~train].max(),
                                         prompt_strain_stride_diff=abs(fac)*qerr,
                                         cond=sv[0]/sv[-1],rank=rank))
    return rows


def run(sources,orders,tag):
    rows=[]; summary=[]
    for source in sources:
        for n in orders:
            models=analyze(source,n)
            def score(a):
                return max(a["train_max_err_over_peak"],a["test_max_err_over_peak"])
            ordered=sorted(models,key=score)
            base=ordered[0]
            for bound in (1e-6,1e-8,1e-10):
                kept=[i for i in models if score(i)<=bound]
                if kept:
                    v=np.array([complex(i["z_re"],i["z_im"]) for i in kept])
                    summary.append(dict(source=source,evolution_N=n,trace_threshold=bound,
                                        models=len(v),best_score=score(base),
                                        best_z_re=base["z_re"],best_z_im=base["z_im"],
                                        min_re=v.real.min(),max_re=v.real.max(),
                                        min_im=v.imag.min(),max_im=v.imag.max(),
                                        median_re=np.median(v.real),median_im=np.median(v.imag)))
            rows.extend(models)
            print(source,n,"best",base["z_re"],base["z_im"],"score",score(base),flush=True)
    write(f"linear_td_impulse_cubic_{tag}_fits.csv",rows)
    if summary:
        write(f"linear_td_impulse_cubic_{tag}_summary.csv",summary)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sources",nargs="+")
    cli.add_argument("--orders",nargs="+",type=int,default=[48,64,96])
    cli.add_argument("--tag",default="checks")
    opt=cli.parse_args()
    with threadpool_limits(1):
        run(opt.sources,opt.orders,opt.tag)
