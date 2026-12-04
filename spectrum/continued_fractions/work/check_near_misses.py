"""Verify four independently refined candidate detunings using the radial ODE."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from near_extremal import DATA, complex_root, shooting_residual


def named_minimum(guess):
    sys.path.insert(0,str(Path(__file__).resolve().parent/"solver"))
    from leaver import solve
    roots=[pd.read_csv(DATA/f"qnm_22{n}.csv",float_precision="round_trip") for n in (0,1)]
    grid=roots[0].chi.to_numpy()
    j=np.searchsorted(grid,guess)
    lo,hi=grid[j-1:j+1]
    def values(t):
        chi=lo+t*(hi-lo)
        ws=[]
        for n,r in enumerate(roots):
            seed=np.interp(chi,grid,r.Re)+1j*np.interp(chi,grid,r.Im)
            w,_=solve(2,2,n,chi,seed,N=14000)
            ws.append(w)
        d=(ws[0]-ws[1])+(ws[0]-ws[0].conjugate())
        return chi,d,abs(d/ws[1].imag)
    optimum=minimize_scalar(lambda t: abs(values(t)[1])**2,bounds=(0,1),
                            method="bounded",options={"xatol":2e-8})
    chi,d,q=values(optimum.x)
    return pd.Series(dict(product_id=90120,target_id=18,chi_direct=chi,
                          delta_re=d.real,delta_im=d.imag,q_direct=q))


def main():
    tab=pd.read_csv(DATA/"atlas_accidental_refined.csv",float_precision="round_trip")
    modes=pd.read_csv(DATA/"atlas_modes.csv").set_index("id")
    products=pd.read_csv(DATA/"atlas_products.csv.gz").set_index("product_id")
    examples=([113,.92257359],[234372,.97859895],[90120,.9999418303],[91073,.9999686121])
    rows=[]
    for pid,guess in examples:
        subset=tab[tab.product_id==pid]
        selection="dense crossing screen"
        if subset.empty:
            # The named cubic's closest approach misses zero in the real
            # component and is explicitly followed even outside the dense screen.
            assert pid==90120
            record=named_minimum(guess)
            selection="fixed named channel"
        else:
            record=subset.loc[abs(subset.chi_direct-guess).idxmin()]
        pid=int(record.product_id)
        cat=products.loc[pid]
        chi=record.chi_direct
        eps=math.sqrt((1-chi)*(1+chi))
        form=("++","+-","+++","++-","+--")[cat.form_code]
        ids=[int(getattr(cat,code)) for code in "abc"[:len(form)]]
        target=int(record.target_id)
        delta_cf=complex(record.delta_re,record.delta_im)
        deltas=[]
        for xm,ray,rtol,y0 in [(.84,52,2.5e-12,.23),(1.13,65,6e-13,.35)]:
            nus={}
            for i in set(ids+[abs(target)]):
                mode=modes.loc[i]
                z=pd.read_csv(DATA/mode.source,float_precision="round_trip")
                w0=np.interp(chi,z.chi,z.Re)+1j*np.interp(chi,z.chi,z.Im)
                x0=2*(w0-mode.m/2)/eps
                fun=lambda x: shooting_residual(int(mode.l),int(mode.m),eps,x,
                                                 tol=rtol,ray=ray,xm=xm,y0=y0,order=76)
                nus[i]=complex_root(fun,x0,3e-7)
            p=sum(nus[i] if sign=="+" else -nus[i].conjugate() for i,sign in zip(ids,form))
            t=nus[abs(target)]
            if target<0:
                t=-t.conjugate()
            deltas.append(eps*(p-t)/2)
        d=deltas[-1]
        rows.append([pid,target,chi,selection,delta_cf.real,delta_cf.imag,record.q_direct,
                     d.real,d.imag,abs(d-delta_cf),abs(d-deltas[0])])
    with (DATA/"ode_near_misses.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow("product_id target_id chi selection Re_Delta_CF Im_Delta_CF q_CF Re_Delta_ODE Im_Delta_ODE abs_ODE_minus_CF change_between_ODE_settings".split())
        out.writerows(rows)


if __name__=="__main__":
    main()
