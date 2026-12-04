"""Laplace projection from real-time observations of the state at many radii.

For the impulse state X'=GX, form I_j=integral_0^h exp(-s t) X(t_j+t)dt
and B_j=X(t_j)-exp(-s h)X(t_j+h). Then (sI-G)I_j=B_j. Fit the initial
state X(0) by the B_j on alternate radii, and apply the same weights to
the I_j. This is data-driven resolvent projection; at full rank it equals
the semidiscrete resolvent. SVD truncation and out-of-sample radii quantify
closure and amplification. No radial matrix is inverted in the inference.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse

import numpy as np
from scipy.integrate import newton_cotes
from scipy import linalg
from threadpoolctl import threadpool_limits

from evolution_td import RWZGrid
from evolution_td_cut import DATA, write
from evolution_td_impulse_cubic import physical
from evolution_td_impulse_cubic_select import alternative_shapes,OMEGA


def source_data(source,n):
    if not (source.startswith("bump_") or source.startswith("flat_")):
        return physical(source,n)
    s=-1j*OMEGA
    grid=RWZGrid(n)
    name=source.removesuffix("_discrete")
    u,du,ddu=next(a[1:] for a in alternative_shapes(grid) if a[0]==name)
    f=(grid.p*ddu+(grid.pp+4*s*grid.b)*du-
       (grid.vbar+8*grid.sigma*s+grid.mass*s*s)*u)/np.sqrt(6)
    if source.endswith("_discrete"):
        f=(grid.space@u+s*(grid.advection@u)-s*s*grid.mass*u)/np.sqrt(6)
    return 2,s,f,0j,np.sqrt(6)


def calculate(source,n):
    ell,s,shape,contact,fac=source_data(source,n)
    grid=RWZGrid(n,ell)
    t=np.arange(0.,90.001,1/32)
    u,v=grid.evolve(t,initial=(0.,-shape/grid.mass),full=True,velocity=True)
    state=np.column_stack((u,v))
    size=n+1
    seed=state[0]
    # Equalize displacement and velocity scales for fitting whole-state copies.
    var=np.r_[np.full(size,1/max(abs(u).max(),1e-300)),
              np.full(size,1/max(abs(v).max(),1e-300))]
    rows=[]
    for h in (1.,2.,4.):
        p=round(h*32)
        w=np.zeros(p+1)
        for j in range(0,p,8):
            w[j:j+9]+=newton_cotes(8,equal=1)[0]/32
        w=w*np.exp(-s*t[:p+1])
        for last in (24,48,80):
            for stride in (8,16):
                ids=np.arange(0,round(last*32)+1,stride)
                b=(state[ids]-np.exp(-s*h)*state[ids+p]).T
                current=state[ids[:,None]+np.arange(p+1)]
                panel=(w@current).T
                for phase in (0,1):
                    keep=np.arange(size)%2==phase
                    keep=np.r_[keep,keep]
                    weighted=(var[:,None]*b)[keep]
                    uu,sv,vh=linalg.svd(weighted,full_matrices=False)
                    for cutoff in (1e-5,1e-7,1e-9,1e-11,1e-12,1e-13):
                        rank=sum(sv>sv[0]*cutoff)
                        coeff=vh[:rank].conj().T@((uu[:,:rank].conj().T@(var*seed)[keep])/sv[:rank])
                        target=panel@coeff
                        err=var*(b@coeff-seed)
                        z=contact+fac*target[0]
                        defect=abs(target[size:]-s*target[:size])
                        rows.append(dict(source=source,N=n,h=h,last_start=last,spacing=stride/32,
                                         first_trained_probe=phase,svd_cutoff=cutoff,rank=rank,
                                         z_re=z.real,z_im=z.imag,
                                         train_max_scaled_defect=max(abs(err[keep])),
                                         withheld_max_scaled_defect=max(abs(err[~keep])),
                                         velocity_rel_defect=max(defect)/max(abs(target[size:])),
                                         tv_time_coeff=sum(abs(coeff)),
                                         effective_condition=sv[0]/sv[rank-1]))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources",nargs="+")
    p.add_argument("--orders",nargs="+",type=int,default=[64,96])
    p.add_argument("--tag",default="checks")
    args=p.parse_args()
    with threadpool_limits(1):
        rows=[]
        for source in args.sources:
            for n in args.orders:
                r=calculate(source,n)
                rows+=r
                a=min(r,key=lambda r:max(r["train_max_scaled_defect"],r["withheld_max_scaled_defect"]))
                print(source,n,a["z_re"],a["z_im"],a["withheld_max_scaled_defect"],flush=True)
    write(f"linear_td_impulse_cubic_panels_{args.tag}.csv",rows)
