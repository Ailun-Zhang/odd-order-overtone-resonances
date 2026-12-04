"""Check the *entire* time-reconstructed cubic field against its local equations."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse

import numpy as np
from scipy.integrate import newton_cotes
from threadpoolctl import threadpool_limits

from evolution_td import RWZGrid
from evolution_td_cut import integrate_prompt,write
from evolution_td_impulse_cubic import physical
from evolution_td_impulse_cubic_moments import smooth_kernel
from evolution_td_impulse_cubic_select import qualify,SPLITS


def recover(grid,shape,ell,s,configs):
    t=np.arange(0.,160.0001,1/32)
    u,v=grid.evolve(t,initial=(0.,-shape/grid.mass),full=True,velocity=True)
    history=np.column_stack((u,v))
    size=len(grid.sigma)
    for h,degree,q,eps in sorted(configs):
        co,_,_,_=smooth_kernel(ell,s,h,degree,q,eps)
        step=round(h*32)
        weight=np.zeros(step+1)
        for j in range(0,step,8):
            weight[j:j+9]+=newton_cotes(8,equal=1)[0]/32
        weight=weight*np.exp(-s*t[:step+1])
        for start in SPLITS:
            initial=t<=start
            prompt=0 if not start else integrate_prompt(t[initial],history[initial]*
                                                        np.exp(-s*t[initial,None]),1)
            # Shift each panel's exponential weight to its own left endpoint.
            idx=round(start*32)
            windows=np.lib.stride_tricks.sliding_window_view(history[idx:],step+1,axis=0)[::step]
            panels=windows[:len(co)]@weight
            state=prompt+np.exp(-s*start)*(co@panels)
            yield (h,degree,q,eps,start),state[:size],state[size:]


def checks(source,n,configs):
    ell,s,r,contact,fac=physical(source,n)
    grid=RWZGrid(n,ell)
    rows=[]
    for key,u,v in recover(grid,r,ell,s,configs):
        dt=v-s*u
        rv=(grid.space@u+grid.advection@v-grid.mass*s*v)-r
        ru=(grid.space@u+s*(grid.advection@u)-grid.mass*s*s*u)-r
        h,d,q,reg,start=key
        z=contact+fac*u[0]
        mask=(grid.sigma>.1)&(grid.sigma<.9)
        den=max(abs(r))
        rows.append(dict(source=source,N=n,h=h,degree=d,qnm_pairs=q,ridge=reg,
                         t_start=start,z_re=z.real,z_im=z.imag,
                         max_v_minus_su=max(abs(dt)),vel_rel=max(abs(dt))/max(abs(v)),
                         force_residual_rel=max(abs(ru))/den,
                         force_interior_residual_rel=max(abs(ru[mask]))/den,
                         state_force_rel=max(abs(rv))/den,source_peak=den,
                         sigma_largest_velocity_defect=grid.sigma[abs(dt).argmax()],
                         sigma_largest_force_defect=grid.sigma[abs(ru).argmax()]))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources",nargs="+")
    p.add_argument("--orders",nargs="+",type=int,default=[64,80,96])
    p.add_argument("--tag",default="closure")
    opt=p.parse_args()
    _,configs=qualify()
    with threadpool_limits(1):
        rows=[r for source in opt.sources for n in opt.orders for r in checks(source,n,configs)]
    write(f"linear_td_impulse_cubic_{opt.tag}.csv",rows)
