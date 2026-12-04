"""Controlled scri fits with explicit branch rejection and a near-resonant calibration."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import numpy as np
from numpy.polynomial import Chebyshev,Polynomial
from threadpoolctl import threadpool_limits
from evolution_td import RWZGrid,W220
from measure_cubic import waveform,interpolate_source,write,DATA
from causal_fit import design,manufactured
from ringdown_fit import temporal_filter


def run(args):
    rows, record_rows = [],[]
    for src in args.sources:
        if src=="manufactured":
            keys=manufactured(RWZGrid(88).sigma)
        else:
            with np.load(DATA/src) as dat: keys=dict(dat)
        ell,w = int(keys["ell"]),complex(keys["w"])
        for order in args.orders:
            for initial in args.initial:
                t,h3,parent=waveform(keys,ell,order,args.amplitude,initial,args.method)
                extra_freqs = ()
                if args.cascade:
                    other = np.load(DATA/f"cubic_td_cascade_{ell}{ell}_N64.npz")
                    g = RWZGrid(order,ell)
                    we = complex(other["w"])
                    B = complex(other["B440"])
                    unit = g.evolve(t,drive=(interpolate_source(other,g.sigma),-1j*we))
                    fac = np.sqrt((ell-1)*ell*(ell+1)*(ell+2))/2
                    h3 += fac*B*(unit+other["contact"]*np.exp(-1j*we*t))
                    if args.amplitude!=1:
                        raise ValueError("Measured cascade amplitude assumes unit parent.")
                    extra_freqs = (we,)
                tag=dict(source=src,N=order,initial=initial,integrator=args.method,
                         cascade440=int(args.cascade),channel=ell*11)
                record_rows += [dict(**tag,tau=tt,h3_re=z.real,h3_im=z.imag,
                                  h1_re=v.real,h1_im=v.imag) for tt,z,v in zip(t,h3,parent)]
                for lag in args.lags:
                    for degree in args.degrees:
                        tf,filtered=temporal_filter(t,h3,w,degree,lag)
                        poly=Chebyshev.basis(degree,domain=[0,1])
                        response=abs(poly(np.exp(-1j*w*lag)))
                        gain=np.sum(abs(poly.convert(kind=Polynomial).coef))/response
                        for span in args.spans:
                            for count in args.pairs:
                                for include_extra in ((False,True) if extra_freqs else (False,)):
                                    extra=extra_freqs if include_extra else ()
                                    a,inv,cond,rank,det=design(w,ell,span,count,12.,0,2,extra)
                                    for start in args.starts:
                                        ix=int(round(start/.25))
                                        take=slice(ix, ix+len(a))
                                        y=filtered[take]
                                        if len(y)!=len(a): continue
                                        coeff=inv@y
                                        normal=np.exp(-1j*W220*t[take])
                                        a0=np.vdot(normal,parent[take])/np.vdot(normal,normal)
                                        norm=a0**3 if ell==6 else abs(a0)**2*a0
                                        z=coeff[-1]*np.exp(1j*w*start)/(det*norm)
                                        resid=np.linalg.norm(a@coeff-y)/np.linalg.norm(y)
                                        rows.append(dict(**tag,start_M=start,span_M=span,
                                            lag_M=lag,degree=degree,qnm_pairs=count,include_440=int(include_extra),
                                            cut_gain_max=1/response,noise_gain_max=gain,
                                            parent_re=a0.real,parent_im=a0.imag,z_re=z.real,z_im=z.imag,
                                            rel_residual=resid,condition=cond,rank=rank))
    write(args.tag+"_fits.csv",rows)
    write(args.tag+"_strain.csv",record_rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources",nargs="+")
    p.add_argument("--orders",nargs="+",type=int,default=[48,64,80])
    p.add_argument("--initial",nargs="+",default=["zero"])
    p.add_argument("--degrees",nargs="+",type=int,default=[10,12,14,16,18])
    p.add_argument("--lags",nargs="+",type=float,default=[2.,2.5,3.])
    p.add_argument("--starts",nargs="+",type=int,default=[6,8,10,12,14,16,18,20])
    p.add_argument("--spans",nargs="+",type=int,default=[20,28])
    p.add_argument("--pairs",nargs="+",type=int,default=[4,5])
    p.add_argument("--method",choices=["expm","dop853"],default="expm")
    p.add_argument("--amplitude",type=complex,default=1.+0j)
    p.add_argument("--cascade",action="store_true")
    p.add_argument("--tag",default="endpoint_wavefit")
    with threadpool_limits(1):
        run(p.parse_args())
