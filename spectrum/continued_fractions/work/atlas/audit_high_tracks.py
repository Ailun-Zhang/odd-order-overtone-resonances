"""Check the 52 positive-m near-extremal trajectories with small steps in acos(chi)."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from build_atlas import DATA, write_rows
from full_validation import DEST, solve, solve_x


def trace(pair):
    key,rows=pair
    l,m,k=key
    order=sorted(rows,key=lambda r:-r[0])
    ch0,w,A=order[0]
    t=math.acos(ch0)
    z=(w-ch0*m/2)/math.sin(t)
    old_t,old_z=None,None
    saved=[]
    for chi,ref,_ in order[1:]:
        desired=math.acos(chi)
        worst=0.
        while desired-t>1e-13:
            step=min(.0008,desired-t)
            while True:
                nt=t+step
                ch,ep=math.cos(nt),math.sin(nt)
                pred=z if old_t is None else z+(z-old_z)*step/(t-old_t)
                depth=max(720,math.ceil(30/ep))
                w,B=solve(l,m,k,ch,ch*m/2+ep*pred,A,N=depth,rinv=k,eps=ep)
                zz=(w-ch*m/2)/ep
                if abs(zz-pred)<.009:
                    break
                if step<.00001:
                    raise ArithmeticError((key,ch,zz,pred))
                step*=.5
            old_t,old_z,t,z,A=t,z,nt,zz,B
            worst=max(worst,abs(zz-pred))
        ep=math.sin(t)
        ch=math.cos(t)
        doubled,_,err=solve_x(l,m,k,ch,ep,z,2*depth,inversion=k+1)
        w=ch*m/2+ep*doubled
        saved.append(dict(l=l,m=m,k=k,chi=chi,Re=w.real,Im=w.imag,
                          max_scaled_step_correction=worst,depth_inversion_shift=ep*abs(doubled-z),
                          abs_difference_to_published=abs(w-ref)))
        z=doubled
    return saved


if __name__=="__main__":
    tracks={}
    with (DATA/"branch_extended_tracks.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            if float(r["chi"])<.975:
                continue
            key=tuple(int(r[x]) for x in ("l","m","k"))
            tracks.setdefault(key,[]).append((float(r["chi"]),complex(float(r["Re"]),float(r["Im"])),
                                              complex(float(r["A_re"]),float(r["A_im"]))))
    with ProcessPoolExecutor(5) as pool:
        rows=[r for group in pool.map(trace,sorted(tracks.items())) for r in group]
    write_rows(DEST/"high_branch_audit.csv",rows)
    print("Maximum difference",max(r["abs_difference_to_published"] for r in rows))
    for r in rows:
        if r["abs_difference_to_published"]>2e-7:
            print(r)
            break
