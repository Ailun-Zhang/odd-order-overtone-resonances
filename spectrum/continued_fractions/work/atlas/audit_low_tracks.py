"""Continuous small-spin-step check from the verified chi=.975 near-horizon labels."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import math

import numpy as np

from build_atlas import DATA, Spectrum, write_rows
from full_window import extend_spectrum
from full_validation import DEST, extra_low, solve, solve_x


def init():
    global spec
    spec=Spectrum()
    extend_spectrum(spec)


def trace(i):
    mode=spec.modes[i]
    j0=int(np.argmin(abs(spec.chi-.975)))
    x,w,A=.975,spec.w[i,j0],spec.A[i,j0]
    xo,wo=spec.chi[j0+1],spec.w[i,j0+1]
    rows=[]
    for j in range(j0-1,-1,-1):
        target=spec.chi[j]
        worst=0.
        while x-target>2e-14:
            step=min(.001,x-target)
            while True:
                new=x-step
                pred=w+(w-wo)*(new-x)/(x-xo)
                inv=max(mode.n,round(abs(w.imag)/.21))
                z,B=solve(mode.l,mode.m,mode.n,new,pred,A,N=1800,rinv=inv)
                if abs(z-pred)<.006:
                    break
                if step<.000025:
                    raise ArithmeticError((mode,new,abs(z-pred)))
                step*=.5
            worst=max(worst,abs(z-pred))
            xo,wo,x,w,A=x,w,new,z,B
        new,A,depth,change=extra_low(mode,target,w,A,tol=3e-10)
        w=new
        err=abs(w-spec.w[i,j])
        rows.append(dict(id=i,l=mode.l,m=mode.m,k=mode.n,chi=target,Re=w.real,Im=w.imag,
                         A_re=A.real,A_im=A.imag,depth=depth,depth_inversion_shift=change,
                         max_step_predictor_error=worst,abs_difference_to_published=err))
    return rows


def reverse(i):
    mode=spec.modes[i]
    with (DEST/"branch_continuation_audit.csv").open(newline="") as f:
        back={float(r["chi"]):complex(float(r["Re"]),float(r["Im"])) for r in csv.DictReader(f)
              if int(r["id"])==i}
    j0=int(np.argmin(abs(spec.chi-.975)))
    back[.975]=spec.w[i,j0]
    w=back[0.]
    t=0.
    old_t,old_w=None,None
    rows=[]
    for j in range(1,j0+1):
        desired=math.asin(spec.chi[j])
        worst=0.
        while desired-t>1e-13:
            step=min(.00125,desired-t)
            while True:
                new=t+step
                ch=math.sin(new)
                ep=math.cos(new)
                pred=w if old_t is None else w+(w-old_w)*step/(t-old_t)
                inv=max(mode.n,round(abs(w.imag)/.19))
                xx,A,res=solve_x(mode.l,mode.m,mode.n,ch,ep,(pred-ch*mode.m/2)/ep,1600,inversion=inv)
                z=ch*mode.m/2+ep*xx
                if abs(z-pred)<.006 and res<2e-7:
                    break
                if step<.00002:
                    raise ArithmeticError((mode,ch,z,pred,res))
                step*=.5
            old_t,old_w,t,w=t,w,new,z
            worst=max(worst,abs(z-pred))
        verified,_=solve(mode.l,mode.m,mode.n,spec.chi[j],w,A,N=3600,rinv=inv+2)
        rows.append(dict(id=i,l=mode.l,m=mode.m,k=mode.n,chi=spec.chi[j],Re=verified.real,
                         Im=verified.imag,abs_forward_backward_difference=abs(verified-back[spec.chi[j]]),
                         max_step_predictor_error=worst,depth_inversion_shift=abs(verified-w)))
        w=verified
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forward",action="store_true")
    args=parser.parse_args()
    ids=[a.id for a in Spectrum().modes if a.family=="ZDM"]
    with ProcessPoolExecutor(5,initializer=init) as pool:
        rows=[v for group in pool.map(reverse if args.forward else trace,ids) for v in group]
    if args.forward:
        write_rows(DEST/"branch_forward_audit.csv",rows)
        print("Maximum forward/back closure:",max(r["abs_forward_backward_difference"] for r in rows))
        raise SystemExit
    write_rows(DEST/"branch_continuation_audit.csv",rows)
    for i in ids:
        bad=[r for r in rows if r["id"]==i and r["abs_difference_to_published"]>1e-7]
        if bad:
            print(i,(bad[0]["l"],bad[0]["m"],bad[0]["k"]),len(bad),
                  "largest disagreeing spin",bad[0]["chi"],"Schwarzschild",bad[-1]["Re"],bad[-1]["Im"])
