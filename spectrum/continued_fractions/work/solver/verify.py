"""Independent depth/precision, angular-basis and reverse-continuation checks."""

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

from leaver import angular_seed, epsilon, solve
from tracks import CHECKS, DATA, all_tasks


SUFFIX = ".dll" if sys.platform=="win32" else ".so"
_wide=ct.CDLL(str(Path(__file__).with_name("fractions_wide"+SUFFIX)))
_wide.radial.argtypes=[ct.c_double]*6+[ct.c_int]*3+[ct.POINTER(ct.c_double)]
_wide.radial.restype=None


def wide_fraction(w,l,m,chi,N,inv):
    a=angular_seed(l,m,chi*w)
    out=(ct.c_double*2)()
    _wide.radial(w.real,w.imag,a.real,a.imag,chi,epsilon(chi),m,inv,N,out)
    return complex(*out)


def run_one(task):
    l,m,n,original=task
    if not original:
        # Use an alternative inversion and binary128 recurrence on the polished
        # tables. Keep the original x87 test available for reproducing raw QA.
        global _wide
        _wide=ct.CDLL(str(Path(__file__).with_name("fractions_quad"+SUFFIX)))
        _wide.radial.argtypes=[ct.c_double]*6+[ct.c_int]*3+[ct.POINTER(ct.c_double)]
        _wide.radial.restype=None
    data=np.genfromtxt(DATA/f"qnm_{l}{m}{n}.csv",names=True,delimiter=",")
    worst_A=(0.,0.); worst_wide=(0.,0.); worst_reverse=(0.,0.)
    for row in data:
        ch=row["chi"]
        w=complex(row["Re"],row["Im"]); a=complex(row["A_re"],row["A_im"])
        depth=int(row["radial_depth"])*2; inv=n+1
        si=angular_seed(l,m,ch*w)
        worst_A=max(worst_A,(abs(si-a),ch))
        # Independent spherical angular solve, different radial inversion and
        # twice the stored depth in the applicable precision build.
        d=4e-6*min(1.,max(epsilon(ch),abs(w-.5*m)))
        f=wide_fraction(w,l,m,ch,depth,inv)
        derivative=(wide_fraction(w+d,l,m,ch,depth,inv)-wide_fraction(w-d,l,m,ch,depth,inv))/(2*d)
        worst_wide=max(worst_wide,(abs(f/derivative),ch))

    def nsolve(t,wp,ap,bracket_depth):
        ch=math.sin(t)
        depth=max(460,math.ceil(95/epsilon(ch)))
        if not original:
            depth=max(depth,bracket_depth//2)
        return solve(l,m,n,ch,wp,ap,N=depth,rinv=n+1)

    ts=np.arcsin(data["chi"])
    rev_w=complex(data[-1]["Re"],data[-1]["Im"])
    rev_a=complex(data[-1]["A_re"],data[-1]["A_im"])
    rev_t=ts[-1]
    history=[(rev_t,rev_w,rev_a)]
    for i in range(len(ts)-2,-1,-1):
        last_t=rev_t
        for t in np.linspace(last_t,ts[i],3)[1:]:
            if len(history)>1:
                older=history[-2]
                step=(t-rev_t)/(rev_t-older[0])
                wp=rev_w+step*(rev_w-older[1]); ap=rev_a+step*(rev_a-older[2])
            else:
                wp,ap=rev_w,rev_a
            rev_w,rev_a=nsolve(t,wp,ap,int(max(data[i]["radial_depth"],data[i+1]["radial_depth"])))
            rev_t=t
            history.append((t,rev_w,rev_a))
        row=data[i]
        worst_reverse=max(worst_reverse,(abs(rev_w-complex(row["Re"],row["Im"])),row["chi"]))
    return (l,m,n,*worst_wide,*worst_A,*worst_reverse)


if __name__=="__main__":
    raw="--raw" in sys.argv
    names=["l","m","n","max_domega_wide","chi_domega_wide","max_dA_spectral","chi_dA",
           "max_domega_reverse","chi_domega_reverse"]
    filename="raw_validation.csv" if raw else "validation.csv"
    CHECKS.mkdir(exist_ok=True)
    target=CHECKS/filename
    stage=target.with_suffix(".partial")
    failed=False
    with ProcessPoolExecutor(5) as pool, stage.open("w",newline="") as handle:
        writer=csv.writer(handle);writer.writerow(names)
        pending={j:pool.submit(run_one,(*j,raw)) for j in all_tasks()}
        for j,future in pending.items():
            try:
                row=future.result()
                writer.writerow(row)
                handle.flush()
            except Exception as error:
                failed=True
                print("FAILED",j,repr(error),flush=True)
    if failed:
        raise SystemExit(1)
    stage.replace(target)
