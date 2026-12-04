"""Join Schwarzschild ancestry and near-horizon labels, resolving close DMs."""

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

from near_extremal import DATA

sys.path.insert(0,str(Path(__file__).resolve().parent/"solver"))
from leaver import solve
from polish import inversion, fit_root


def main():
    modes=pd.read_csv(DATA/"atlas_modes.csv")
    ends=pd.read_csv(DATA/"branch_extended_tracks.csv").query("chi==0")
    labels={(r.l,r.m,int(r.schwarzschild_n)):int(r.k) for r in ends.itertuples()}
    sch={(r.l,r.m,int(r.k)):int(r.schwarzschild_n) for r in ends.itertuples()}
    rows=[]
    diagnostics=[]
    for r in modes.itertuples(index=False):
        l,m=r.l,r.m
        n=r.n if r.family=="Sch" else sch[l,m,r.n]
        k=labels.get((l,m,n))
        data=pd.read_csv(DATA/r.source,float_precision="round_trip")
        es=data.eps.to_numpy()
        w=(data.Re+1j*data.Im).to_numpy()
        use=es<=.014
        slope=np.polyfit(np.log(es[use]),np.log(-w[use].imag),1)[0]
        rows.append([r.id,l,m,n,'' if k is None else k,'DM' if k is None else 'ZDM',
                     w[-1].real,w[-1].imag,slope])
        if (l,m,n) not in ((3,2,0),(4,3,0),(6,4,0)):
            continue
        # These slowly decaying canonical DMs are particularly close to the
        # near-horizon families on the main grid. Continue below it by stable
        # inversions, with an independently changed depth at the checkpoints.
        last=w[-1]
        old=last
        prev=es[-1]
        older=prev
        for e in np.geomspace(es[-1],.00025,26)[1:]:
            chi=math.sqrt((1-e)*(1+e))
            depth=max(2200,int(14/e))
            pred=last if older==prev else last+(last-old)*(e-prev)/(prev-older)
            inv=inversion(n,m,pred,e,depth)
            try:
                root,_=solve(l,m,n,chi,pred,N=depth,rinv=inv)
            except ArithmeticError:
                # The raw binary64 residual can be poorly conditioned in a
                # deeply inverted fraction. Apply the binary128 Newton step.
                root=pred
            if abs(root-pred)>max(.00025,abs(e-prev)*1.8):
                raise ArithmeticError((l,m,n,e,pred,root))
            wp,_,_,_=fit_root(l,m,n,chi,root,depth,inv)
            wd,_,_,_=fit_root(l,m,n,chi,wp,2*depth,inv+1)
            if abs(wd-wp)>3e-11:
                raise ArithmeticError((l,m,n,e,wp,wd))
            diagnostics.append([l,m,n,e,chi,wd.real,wd.imag,abs(wd-wp)])
            older,prev=prev,e
            old,last=last,wd
    for name,cols,body in [
        ("mode_families.csv","mode_id l m schwarzschild_n near_horizon_k family endpoint_Re endpoint_Im final_window_log_damping_slope",rows),
        ("close_damped_modes.csv","l m n eps chi Re Im abs_changed_depth_inversion",diagnostics)]:
        with (DATA/name).open("w",newline="") as f:
            out=csv.writer(f)
            out.writerow(cols.split())
            out.writerows(body)


if __name__=="__main__":
    main()
