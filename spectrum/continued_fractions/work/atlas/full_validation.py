"""Verify the 25 extra low-spin families at all 60 interior validation spins."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import gzip
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import CubicSpline

from build_atlas import DATA, Spectrum
from full_window import extend_spectrum
from refine_grid import epsilon, solve, solve_x


DEST=DATA/"atlas_full_branch_window"


def extra_low(mode,chi,w0,a0,tol=8e-10):
    ep=epsilon(chi)
    x0=(w0-chi*mode.m/2)/ep
    inv=max(mode.n, round(-w0.imag/.21))
    N=1400
    x,A,err=solve_x(mode.l,mode.m,mode.n,chi,ep,x0,N,inversion=inv)
    w=chi*mode.m/2+ep*x
    for _ in range(6):
        N *= 2
        zz,B=solve(mode.l,mode.m,mode.n,chi,w,A,N=N,rinv=inv+1)
        change=abs(zz-w)
        if change<tol:
            return zz,B,N,change
        w,A=zz,B
    raise ArithmeticError(f"low-spin high-overtone depth failure for {mode.label} at {chi}: {change}")


def init():
    global spectrum
    spectrum=Spectrum()
    extend_spectrum(spectrum)
    # Independent small-step backward continuation anchors the interior nodes.
    # Its agreement with the final all-spin file is checked in audit_low_tracks.py.
    with (DEST/"branch_continuation_audit.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            i=int(row["id"])
            j=int(np.argmin(abs(spectrum.chi-float(row["chi"]))))
            spectrum.w[i,j]=complex(float(row["Re"]),float(row["Im"]))
            spectrum.A[i,j]=complex(float(row["A_re"]),float(row["A_im"]))


def one_track(i):
    mode=spectrum.modes[i]
    u=np.arctanh(spectrum.chi)
    spline=CubicSpline(u,np.column_stack((spectrum.w[i],spectrum.A[i])))
    rows=[]
    for j in np.flatnonzero(spectrum.chi < .975):
        x=spectrum.chi[j+1]
        w,A=spectrum.w[i,j+1],spectrum.A[i,j+1]
        old_x,old_w=None,None
        local=[]
        for k in (3,2,1,0):
            q=u[j]+(k/4)*(u[j+1]-u[j])
            target=np.tanh(q) if k else spectrum.chi[j]
            while x-target>2e-14:
                step=min(.001,x-target)
                while True:
                    nxt=x-step
                    pred=w if old_x is None else w+(w-old_w)*(nxt-x)/(x-old_x)
                    candidate,B,depth,change=extra_low(mode,nxt,pred,A)
                    if abs(candidate-pred)<.006:
                        break
                    if step<.0001:
                        raise ArithmeticError(f"low-spin high-overtone branch jump {mode.label} at {nxt}")
                    step*=.5
                old_x,old_w,x,w,A=x,w,nxt,candidate,B
            if k:
                seed=spline(q)[0]
                local.append([i,j,k,target,epsilon(target),w.real,w.imag,A.real,A.imag,
                              depth,change,abs(w-seed)])
        closure=abs(w-spectrum.w[i,j])
        if closure>5e-8:
            raise ArithmeticError(f"low-spin interval closure {mode.label} at {x}: {closure}")
        rows.extend(r+[closure] for r in local)
    return rows


if __name__=="__main__":
    ids=[a.id for a in Spectrum().modes[1:] if a.family!="Sch"]
    out=DEST/"validation_nodes.csv.gz"
    with ProcessPoolExecutor(5,initializer=init) as pool, gzip.open(out,"wt",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["id","interval","quarter","chi","eps","Re","Im","A_re","A_im","depth",
                         "depth_inversion_shift","shift_from_coarse_spline","left_endpoint_closure"])
        for group in pool.map(one_track,ids):
            writer.writerows(group)
    print("25 additional mode tracks, 60 interior low-spin spectra")
