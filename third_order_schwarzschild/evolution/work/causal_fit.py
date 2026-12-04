"""Remove the Schwarzschild cut background in fits to real, retarded scri strain.

The nuisance model consists of pairs of linear QNMs and Laplace transforms of
smooth gamma densities. A manufactured near-overtone gravity source tests the
same analysis used for the unknown physical amplitude.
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
from scipy import linalg
from threadpoolctl import threadpool_limits
from evolution_td import RWZGrid,W220
from ringdown_fit import spectrum
from measure_cubic import DATA,write,waveform

MIXED = 2*W220-W220.conjugate()


@lru_cache(maxsize=1024)
def design(w,ell,span,count,scale,terms,power,extra=(),dt=.25):
    time = np.arange(0,span+.001,dt)
    poles = np.array(spectrum(ell,count))
    base = np.exp(-1j*time[:,None]*np.r_[poles,-poles.conj(),extra])
    near = np.argmin(abs(w-poles))
    det = w-poles[near]
    divided = base[:,near]*np.expm1(-1j*det*time)/det
    rel = np.arange(power,power+terms)
    tails = (scale/(scale+time[:,None]))**rel
    a = np.column_stack((base,tails,divided))
    norm = np.linalg.norm(a,axis=0)
    b = a/norm
    inverse,rank = linalg.pinv(b,rtol=4e-14,return_rank=True)
    return a,inverse/norm[:,None],np.linalg.cond(b),rank,det


def fit_record(t,wave,parent,ell,w,tag,settings,extra=()):
    rows = []
    for span,count,scale,terms,power in settings:
        a,inverse,cond,rank,det = design(w,ell,span,count,scale,terms,power,extra)
        for start in (2,4,6,8,10,12,14,16,18,20,24):
            ix = int(round(start/.25))
            take = slice(ix,ix+len(a))
            y = wave[take]
            if len(y)!=len(a):
                continue
            coeff = inverse@y
            z = coeff[-1]*np.exp(1j*w*start)/det
            linear = np.exp(-1j*W220*t[take])
            amp = np.vdot(linear,parent[take])/np.vdot(linear,linear)
            z /= (amp**3 if ell==6 else abs(amp)**2*amp)
            rel = np.linalg.norm(a@coeff-y)/np.linalg.norm(y)
            rows.append(dict(**tag,start_M=start,span_M=span,qnm_pairs=count,
                      tail_scale_M=scale,tail_terms=terms,leading_power=power,
                      z_re=z.real,z_im=z.imag,rel_residual=rel,condition=cond,rank=rank))
    return rows


def manufactured(sigma,ell=2,w=MIXED):
    x = sigma
    # Analytic regular forced profile. Its scri value is fixed by construction.
    z0 = (.12+.08j)
    c = (.22-.34j)
    v = z0/(1+.8*x) + c*x*(1-x)
    dv = -.8*z0/(1+.8*x)**2+c*(1-2*x)
    ddv = 1.28*z0/(1+.8*x)**3-2*c
    g = RWZGrid(len(x)-1,ell)
    f = g.p*ddv+(g.pp-4j*w*g.b)*dv+(-g.vbar+8j*w*x+16*w*w*(1+x))*v
    return dict(sigma=x,R=f/np.sqrt(6),w=w,contact=0j,ell=ell)


def run(args):
    rows = []
    settings = [(span,n,scale,k,2) for span in args.spans for n in args.pairs
                for scale in args.scales for k in args.terms]
    for file in args.sources:
        known = file=="manufactured"
        if known:
            keys = manufactured(RWZGrid(80).sigma)
        else:
            with np.load(DATA/file) as data:
                keys = dict(data)
        ell,w = int(keys["ell"]),complex(keys["w"])
        for order in args.orders:
            for initial in args.initial:
                t,y,h1 = waveform(keys,ell,order,1,initial,"expm")
                tag = dict(source=file,N=order,channel=ell*11,initial=initial)
                rows.extend(fit_record(t,y,h1,ell,w,tag,settings))
    write(args.tag+".csv",rows)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources",nargs="+")
    p.add_argument("--orders",type=int,nargs="+",default=[40,56,72])
    p.add_argument("--spans",type=int,nargs="+",default=[24,36,48])
    p.add_argument("--pairs",type=int,nargs="+",default=[4,5])
    p.add_argument("--scales",type=float,nargs="+",default=[8.,16.,28.])
    p.add_argument("--terms",type=int,nargs="+",default=[3,5,7])
    p.add_argument("--initial",nargs="+",default=["zero"])
    p.add_argument("--tag",default="causal_fits")
    with threadpool_limits(1):
        run(p.parse_args())
