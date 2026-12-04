"""Joint fit of the cubic, homogeneous QNMs and a regularized cut continuum.

Each reported estimate uses a single real retarded strain interval. A ridge
penalty controls unresolved continuum coefficients. The cube and both signs
of every homogeneous QNM are freely fitted in a divided-difference basis.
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
from causal_fit import design,manufactured,MIXED
from measure_cubic import waveform,DATA,write
from evolution_td import RWZGrid,W220


@lru_cache(maxsize=64)
def cut_modes(span,gridh,dt,shifts=()):
    tt=np.arange(0.,span+.0001,dt)
    q=.5*(1+np.cos(np.pi*(.5+np.arange(96))/96))
    J=q[None,:]**(tt[:,None]/gridh)/np.sqrt(len(q))
    G=np.column_stack([J]+[J*np.exp(-1j*w*tt[:,None]) for w in shifts])
    return linalg.svd(G,full_matrices=False)[:2]


@lru_cache(maxsize=4096)
def projector(w,ell,span,n,gridh,ridge,dt,extra=(),shifts=()):
    a,_,_,_,det=design(w,ell,span,n,12.,0,2,extra,dt)
    u,sv=cut_modes(span,gridh,dt,shifts)
    factor=1-ridge/np.hypot(ridge,sv)
    def whiten(b):
        return b-u@(factor[:,None]*(u.conj().T@b))
    aw=whiten(a)
    scale=np.linalg.norm(aw,axis=0)
    inv,rank=linalg.pinv(aw/scale,rtol=5e-14,return_rank=True)
    weights=whiten((inv[-1]/scale[-1]).conj()[:,None]).conj().ravel()/det
    return weights,np.linalg.norm(weights,1),rank,np.linalg.cond(aw/scale),abs(weights@a[:,-1]*det-1)


def fit(t,wave,parent,ell,w,tag,settings):
    rows=[]
    dt=round(t[1]-t[0],9)
    for span,n,gridh,ridge in settings:
        v,gain,rank,cond,cal=projector(w,ell,span,n,gridh,ridge,dt)
        for start in (4,6,8,10,12,14,16,18,20,24):
            ix=round(start/dt);sl=slice(ix,ix+len(v))
            if len(t[sl])!=len(v): continue
            linear=np.exp(-1j*W220*t[sl])
            a0=np.vdot(linear,parent[sl])/np.vdot(linear,linear)
            phase=np.exp(1j*w*start)/(a0**3 if ell==6 else abs(a0)**2*a0)
            z=v@wave[sl]*phase
            rows.append(dict(**tag,start_M=start,span_M=span,qnm_pairs=n,
                             cut_mesh_scale=gridh,ridge=ridge,z_re=z.real,z_im=z.imag,
                             max_noise_gain=abs(phase)*gain,constraint_error=cal,rank=rank,
                             scaled_condition=cond))
    return rows


def main(args):
    rows=[]
    settings=[(span,n,h,r) for span in args.spans for n in (3,4,5)
              for h in (2.,4.) for r in args.ridge]
    for src in args.sources:
        if src.startswith("manufactured"):
            x=RWZGrid(112).sigma
            keys=manufactured(x)
            if src!="manufactured":
                # Add an explicit flat term of the form present at a damped
                # Schwarzschild cut. The exact strain at scri stays .12+.08i.
                q=float(src.split("_")[-1])
                ok=x>0
                b=np.zeros_like(x);bp=b.copy();bpp=b.copy()
                b[ok]=np.exp(-q/x[ok])
                bp[ok]=b[ok]*q/x[ok]**2
                bpp[ok]=bp[ok]*(q/x[ok]**2-2/x[ok])
                g=RWZGrid(112)
                w=MIXED
                keys["R"]+=((.12+.08j)/np.sqrt(6))*(g.p*bpp+(g.pp-4j*w*g.b)*bp+
                                (-g.vbar+8j*w*x+16*w*w*(1+x))*b)
        else:
            with np.load(DATA/src) as field: keys=dict(field)
        ell=int(keys["ell"]); w=complex(keys["w"])
        for order in args.orders:
            for init in args.initial:
                tag=dict(source=src,N=order,initial=init)
                t,y,a=waveform(keys,ell,order,1.,init,"expm")
                rows.extend(fit(t,y,a,ell,w,tag,settings))
    write(args.tag+".csv",rows)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("sources",nargs="+")
    ap.add_argument("--orders",nargs="+",type=int,default=[48,64,80])
    ap.add_argument("--initial",nargs="+",default=["zero","pulse"])
    ap.add_argument("--spans",nargs="+",type=int,default=[24,32,40,48,56])
    ap.add_argument("--ridge",nargs="+",type=float,default=[1e-6,1e-8,1e-10])
    ap.add_argument("--tag",default="continuum_wavefits")
    with threadpool_limits(1): main(ap.parse_args())
