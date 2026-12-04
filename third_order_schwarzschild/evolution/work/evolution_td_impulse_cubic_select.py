"""Select low-gain moment functionals on the manufactured control and audit spatial bias."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from collections import defaultdict

import numpy as np
from scipy.integrate import newton_cotes
from threadpoolctl import threadpool_limits

from evolution_td import W220,RWZGrid
from evolution_td_cut import DATA,integrate_prompt,write
from evolution_td_impulse_cubic_moments import smooth_kernel


SPLITS=(0,2,4,8)
OMEGA=2*W220-W220.conjugate()


def read(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))


def K(r):
    return (float(r["h"]),int(r["degree"]),int(r["qnm_pairs"]),float(r["ridge"]))


def qualify():
    controls=read("linear_td_impulse_cubic_moments_ridgevalidate.csv")
    configs=defaultdict(list)
    for r in controls:
        if r["source"]=="manufactured" and int(r["t_start"]) in SPLITS:
            configs[K(r)].append(r)
    passing=[]
    for key,records in configs.items():
        vals=[complex(float(a["z_re"]),float(a["z_im"])) for a in records]
        offset=max(abs(z-(.12+.08j)) for z in vals)
        if offset<1e-5:
            passing.append((float(records[0]["sum_abs_weights"]),key))
    low=min(x[0] for x in passing)
    return controls,{key for gain,key in passing if gain<=2*low}


def alternative_shapes(grid):
    x=grid.sigma
    # U and its first two exact sigma derivatives. Each U vanishes at scri
    # apart from the simple common offset. The bump is identically zero on
    # an open neighborhood of both boundaries, fixing its outgoing amplitude.
    z0=.12+.08j
    stock=[("constant",x*0+z0,x*0,x*0)]
    for k in [4,12,32]:
        e=np.exp(-k*x)
        b=(.05-.08j)/k
        stock.append((f"exp_k{k}",z0+b*(e-1),-b*k*e,b*k*k*e))
    for width in [.4,.12,-8*W220.imag]:
        e=np.zeros_like(x); first=e.copy();second=e.copy()
        good=x>0
        y=x[good]
        e[good]=np.exp(-width/y)
        first[good]=width/y**2*e[good]
        second[good]=e[good]*(width**2/y**4-2*width/y**3)
        b=(.08-.03j)*width
        stock.append((f"flat_{width}",z0+b*e,b*first,b*second))
    for center,width in [(.35,.2),(.1,.05),(.055,.022)]:
        b=(.07-.06j)*width
        w=(x-center)/width
        e=np.zeros_like(x); first=e.copy(); second=e.copy()
        good=abs(w)<1
        v=w[good];den=1-v*v
        e[good]=np.exp(1-1/den)
        log1=-2*v/den**2
        log2=-2/den**2-8*v*v/den**3
        first[good]=e[good]*log1/width
        second[good]=e[good]*(log1**2+log2)/width**2
        stock.append((f"bump_{center}_{width}",z0+b*e,b*first,b*second))
    return stock


def probe(configs):
    s=-1j*OMEGA
    t=np.arange(0,170.00001,1/32)
    out=[]
    for n in [64,96,136]:
        grid=RWZGrid(n)
        shapes=alternative_shapes(grid)
        for name,u,du,ddu in shapes+[(name+"_discrete",u,du,ddu)
                                      for name,u,du,ddu in shapes if name.startswith("bump")]:
            shape=(grid.p*ddu+(grid.pp+4*s*grid.b)*du-
                   (grid.vbar+8*grid.sigma*s+grid.mass*s*s)*u)/np.sqrt(6)
            if name.endswith("_discrete"):
                # This choice enforces the exact semidiscrete transfer at every N
                # and disentangles time extraction from spatial representation.
                shape=(grid.space@u+s*(grid.advection@u)-s*s*grid.mass*u)/np.sqrt(6)
            values=grid.evolve(t,initial=(0.,-shape/grid.mass))
            for h,d,q,eps in sorted(configs):
                coef,ke,gain,pe=smooth_kernel(2,s,h,d,q,eps)
                m=round(h*32)
                weights=np.zeros(m+1)
                for i in range(0,m,8):
                    weights[i:i+9]+=newton_cotes(8,equal=1)[0]/32
                weights=weights*np.exp(-s*t[:m+1])
                for split in SPLITS:
                    early=t<=split
                    prompt=0j if not split else integrate_prompt(t[early],(np.exp(-s*t[early])*
                                            values[early])[:,None],1)[0]
                    panels=np.lib.stride_tricks.sliding_window_view(values[round(32*split):],m+1)[::m]@weights
                    z=np.sqrt(6)*(prompt+np.exp(-s*split)*(coef@panels[:len(coef)]))
                    out.append(dict(shape=name,N=n,t_start=split,h=h,degree=d,qnm_pairs=q,ridge=eps,
                                    source_abs_max=max(abs(shape)),z_re=z.real,z_im=z.imag,
                                    error=abs(z-(.12+.08j))))
    write("linear_td_impulse_cubic_moments_shape_audit.csv",out)
    for name in sorted({r["shape"] for r in out}):
        group=[r["error"] for r in out if r["shape"]==name and r["N"]==136]
        print(name,"N136 median/max",np.median(group),max(group))


def main():
    controls,configs=qualify()
    mixed=read("linear_td_impulse_cubic_moments_ridgephysical.csv")
    selected=[r for r in controls+mixed if K(r) in configs and int(r["t_start"]) in SPLITS]
    write("linear_td_impulse_cubic_moments_selected.csv",selected)
    counts=defaultdict(list)
    for r in selected:
        counts[r["source"]].append(complex(float(r["z_re"]),float(r["z_im"])))
    real=[v for k,arr in counts.items() if "22_N80_real" in k for v in arr]
    counts["pool_of_real_22_lower_inputs"]=real
    sums=[]
    for k,arr in counts.items():
        vals=np.array(arr)
        sums.append(dict(source=k,count=len(vals),median_re=np.median(vals.real),
                         median_im=np.median(vals.imag),min_re=vals.real.min(),max_re=vals.real.max(),
                         min_im=vals.imag.min(),max_im=vals.imag.max()))
    write("linear_td_impulse_cubic_moments_selected_summary.csv",sums)
    probe(configs)


if __name__=="__main__":
    with threadpool_limits(1):
        main()
