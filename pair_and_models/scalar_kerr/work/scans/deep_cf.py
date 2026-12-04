"""Scalar Leaver reference in a horizon-scaled frequency using a long-double C99 tail.

get_poles(a,m) returns n=0,1,2 at given subextremal a. This routine is
intended for deep points (eps < .05). The analytical near solution only
seeds the complex Newton search. Each iteration solves the full Kerr radial
and scalar angular equations. Use --epsilon and --m to check depth refinement.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import ctypes as ct
from functools import lru_cache
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"work"/"matching"))
sys.path.insert(0,str(ROOT/"work"/"solver"))
from leading_cycle import MatchedScalar
from kerr_scalar import angular

import numpy as np


@lru_cache(maxsize=1)
def library():
    suffix = ".dll" if sys.platform=="win32" else ".so"
    binary = HERE/("scalar_cf_wide"+suffix)
    source = HERE/"scalar_cf_wide.c"
    if not binary.exists() or source.stat().st_mtime > binary.stat().st_mtime:
        cc = shutil.which("gcc")
        if cc is None and sys.platform=="win32":
            candidate=Path(shutil.which("gcc") or "gcc")
            if candidate.exists():
                cc = str(candidate)
        if cc is None:
            raise RuntimeError("GCC with C99 complex long-double arithmetic required")
        flags = ["-std=gnu99","-O3","-shared","-static" if sys.platform=="win32" else "-fPIC"]
        env=os.environ.copy()
        env["PATH"]=str(Path(cc).parent)+os.pathsep+env.get("PATH","")
        env["TMPDIR"]=env["TMP"]=env["TEMP"]=str(HERE)
        tmp=HERE/(f"scalar_cf_wide_{os.getpid()}"+suffix)
        subprocess.run([cc,*flags,str(source),"-o",str(tmp),"-lm"],env=env,check=True)
        os.replace(tmp,binary)
    lib=ct.CDLL(str(binary))
    lib.scalar_radial.argtypes = [ct.c_double,ct.c_int,ct.c_int]+[ct.c_double]*4+[ct.c_int,ct.POINTER(ct.c_double)]
    lib.scalar_radial.restype = None
    return lib


@lru_cache(maxsize=2)
def match(m):
    return MatchedScalar(m)


def scaled_root(eps,a,m,n,depth,seed):
    def residual(y):
        w=.5*m+eps*y
        A,_=angular(m,a*w,13)
        out=(ct.c_double*2)()
        library().scalar_radial(eps,m,n,y.real,y.imag,A.real,A.imag,depth,out)
        return complex(*out)
    woff = seed
    val = residual(woff)
    h=3.7e-7*(1+.4j)
    slope = (residual(woff+h)-val)/h
    step=val/slope
    for _ in range(12):
        shifted=woff-step
        val2=residual(shifted)
        if abs(step)<3e-13 or abs(val2)<3e-14:
            return shifted
        slope=(val2-val)/(shifted-woff)
        woff,val=shifted,val2
        step=val/slope
    if eps*abs(step) < 4e-15:
        return woff
    raise ArithmeticError(f"long-double CF m={m}, n={n}, eps={eps}: frequency correction {eps*abs(step)}")


@lru_cache(maxsize=128)
def get_offsets(a,m=2,depth_factor=32):
    eps=math.sqrt((1-a)*(1+a))
    theory=match(m)
    rp=1+eps
    reflection=(theory.fminus/theory.fplus)*np.exp(-theory.D*np.log(2*eps))
    guesses=[]
    for n in (0,1,2):
        nu=1j*(theory.pole_c(n,reflection)-1)
        # omega~m*Omega_H+kappa*nu written with no cancellation.
        seed=-m*(1+eps/(1+a))/(2*rp)+nu/(2*rp)
        guesses.append(scaled_root(eps,a,m,n,math.ceil(depth_factor/eps),seed))
    return tuple(guesses)


def get_poles(a,m=2,depth_factor=32):
    eps=math.sqrt((1-a)*(1+a))
    return np.array([m/2+eps*y for y in get_offsets(a,m,depth_factor)])


def benchmark(eps0,m):
    a=math.sqrt((1-eps0)*(1+eps0))
    eps=math.sqrt((1-a)*(1+a))
    coarse,fine=(get_offsets(a,m,d) for d in (16,32))
    rows=[]
    for n,(c,f) in enumerate(zip(coarse,fine)):
        w=m/2+eps*f
        rows.append({"m":m,"n":n,"a":a,"epsilon":eps,"omega_re":w.real,"omega_im":w.imag,
                    "fullKerr_scaled_frequency_re":f.real,"fullKerr_scaled_frequency_im":f.imag,
                    "coarse_cf_depth":math.ceil(16/eps),"fine_cf_depth":math.ceil(32/eps),
                    "relative_scaled_offset_change":abs(f-c)/abs(f),"absolute_omega_change":eps*abs(f-c)})
    return rows


if __name__=="__main__":
    import argparse,time
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--m",type=int,nargs="+",default=[2,3])
    p.add_argument("--epsilon",type=float,nargs="+",default=[1e-3,1e-4,1e-5])
    args=p.parse_args()
    rows=[]
    for e in args.epsilon:
        for m in args.m:
            start=time.monotonic()
            result=benchmark(e,m)
            print(m,e,"max absolute depth check",max(r["absolute_omega_change"] for r in result),
                  "wall",time.monotonic()-start,flush=True)
            rows.extend(result)
    from run_scans import to_csv
    to_csv(ROOT/"data"/"deep_leaver_refinement.csv",rows)

