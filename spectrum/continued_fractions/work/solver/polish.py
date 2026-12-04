"""Polish all tracked roots in a better-conditioned inversion using IEEE binary128.

An inversion close to the start of the series can lose the relative weight of
the minimal radial solution for deeply damped modes at tiny horizon separation.
The frequency-label continuation is done in tracks.py. Here its already located
simple zeros are polished, preserving ancestry.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import ctypes as ct
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from leaver import SPIN, angular_seed, epsilon
from tracks import CHECKS, DATA, FIELDS, all_tasks, generate


SUFFIX = ".dll" if sys.platform=="win32" else ".so"
_wide=ct.CDLL(str(Path(__file__).with_name("fractions_quad"+SUFFIX)))
_out_type=ct.c_double*2
_wide.radial.argtypes=[ct.c_double]*6+[ct.c_int]*3+[ct.POINTER(ct.c_double)]
_wide.radial.restype=None
_wide.angular_cf.argtypes=[ct.c_double]*4+[ct.c_int]*3+[ct.POINTER(ct.c_double)]
_wide.angular_cf.restype=None


def angular_wide(c,l,m):
    """Find the angular CF zero to extended internal precision around its spectral seed."""
    a=angular_seed(l,m,c)
    i=l-max(abs(SPIN),abs(m))
    def f(z):
        out=_out_type()
        _wide.angular_cf(c.real,c.imag,z.real,z.imag,m,i,64,out)
        return complex(*out)
    v=f(a)
    h=1.5e-5
    if abs(v)>4e-16:
        a -= v/((f(a+h)-f(a-h))/(2*h))
    return a,abs(f(a))


def wide_radial(w,a,m,ch,inv,N):
    out=_out_type()
    _wide.radial(w.real,w.imag,a.real,a.imag,ch,epsilon(ch),m,inv,N,out)
    return complex(*out)


def inversion(n,m,w,eps,N):
    # When w stays finite away from m/2 while eps -> 0, move the matching
    # coefficient deeper into the Leaver expansion; retain the n inversion for ZDMs.
    return min(N//4,n+max(0,round(3.5*abs(w-.5*m)/eps)-10))


def fit_root(l,m,n,ch,w,depth,inv):
    def fraction(z):
        a,_=angular_wide(ch*z,l,m)
        return wide_radial(z,a,m,ch,inv,depth)
    h=8e-8*min(1.,max(epsilon(ch),abs(w-.5*m)))
    for _ in range(5):
        v=fraction(w)
        g=(fraction(w+h)-fraction(w-h))/(2*h)
        shift=v/g
        if abs(shift)>3e-5 or not np.isfinite(shift):
            raise ArithmeticError(f"Polish escaped at {(l,m,n)}, {ch}, {inv}, {w}, {shift}")
        w-=shift
        if abs(shift)<5e-14:
            break
    else:
        if abs(shift)>3e-10:
            raise ArithmeticError(f"Polish unstable at {(l,m,n)}, {ch}, {inv}, {w}, {shift}")
    a,ang=angular_wide(ch*w,l,m)
    return w,a,abs(wide_radial(w,a,m,ch,inv,depth)),ang


def polish(job):
    l,m,n=job
    path=DATA/f"qnm_{l}{m}{n}.csv"
    with path.open() as handle:
        raw=list(csv.DictReader(handle))
    if "radial_inversion" in raw[0]:
        # A restart after a partially completed run recalculates this track's
        # original baseline, keeping the precision-comparison statistic meaningful.
        generate(job)
        with path.open() as handle:
            raw=list(csv.DictReader(handle))
    deltas=[];rows=[]
    for row in raw:
        ch=float(row["chi"]);eps=float(row["eps"])
        w0=complex(float(row["Re"]),float(row["Im"]))
        a0=complex(float(row["A_re"]),float(row["A_im"]))
        N=int(row["radial_depth"])
        inv=inversion(n,m,w0,eps,N)
        w,a,_,_=fit_root(l,m,n,ch,w0,N,inv)
        for _ in range(5):
            depth=2*N
            v,a,r,ar=fit_root(l,m,n,ch,w,depth,inv)
            diff=abs(v-w)
            if diff<4e-12 or (diff<1.0e-10 and depth>2_000_000):
                break
            w,N=v,depth
        else:
            raise ArithmeticError(f"Wide root failed depth {job} at chi={ch}, last {diff}")
        rows.append((ch,eps,v.real,v.imag,a.real,a.imag,depth,diff,r,ar,inv))
        deltas.append((abs(v-w0),ch,abs(a-a0)))
    stage=path.with_suffix(".polish")
    with stage.open("w",newline="") as handle:
        writer=csv.writer(handle);writer.writerow([*FIELDS,"radial_inversion"]);writer.writerows(rows)
    stage.replace(path)
    high=max(deltas)
    return (*job,high[0],high[1],max(x[2] for x in deltas))


if __name__=="__main__":
    CHECKS.mkdir(exist_ok=True)
    summary=CHECKS/"polish_shifts.csv"
    stage=summary.with_suffix(".partial")
    failed=False
    with ProcessPoolExecutor(5) as workers, stage.open("w",newline="") as h:
        writer=csv.writer(h)
        writer.writerow(["l","m","n","max_abs_domega","chi_max","max_abs_dA"])
        pending={j:workers.submit(polish,j) for j in all_tasks()}
        for job,f in pending.items():
            try: writer.writerow(f.result());h.flush()
            except Exception as error:
                failed=True
                print("FAILED",job,repr(error),flush=True)
    if failed:
        raise SystemExit(1)
    stage.replace(summary)
