"""Generate the 124 Schwarzschild-connected mode tracks on data/spin_grid.csv."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from leaver import SPIN, angular_residual, angular_seed, epsilon, residual, solve


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/"data"
CHECKS = DATA/"solver_checks"
FIELDS = ["chi","eps","Re","Im","A_re","A_im","radial_depth","depth_change","radial_residual","angular_residual"]


def schwarzschild(l,n):
    z = ((l+.5)-(2+.14*(n+.5)**2)/(l+.5))/(3*math.sqrt(3))-.194j*(n+.5)
    return solve(l,0,n,0.,z, N=900)


def depth_root(l,m,n,chi,w_approx,a_approx):
    eps = epsilon(chi)
    depth = math.ceil(max(230,24/eps))
    w,a = solve(l,m,n,chi,w_approx,a_approx,N=depth)
    for _ in range(10):
        higher = depth*2
        w2,a2 = solve(l,m,n,chi,w,a,N=higher)
        diff = abs(w2-w)
        # Near-threshold ZDM detunings can be small differences of four frequencies.
        zdm = m>0 and abs(w-.5*m)<4*eps and abs(w.imag)<5*eps
        tolerance = 7e-14 if zdm else 3e-11
        if diff <= tolerance:
            return w2,a2,higher,diff
        depth,w,a = higher,w2,a2
    raise ArithmeticError(f"Depth failed chi={chi}, {(l,m,n)}, w={w}, N={depth}, shift={diff}")


def step(l,m,n,t,history,level=0):
    chi=math.sin(t)
    ts,ws,As = zip(*history[-2:])
    if len(ts)>1:
        scale=(t-ts[-1])/(ts[-1]-ts[-2])
        wp=ws[-1]+scale*(ws[-1]-ws[-2])
        ap=As[-1]+scale*(As[-1]-As[-2])
    else:
        wp,ap=ws[-1],As[-1]
    try:
        w,a,N,diff=depth_root(l,m,n,chi,wp,ap)
        near_zdm = m>0 and abs(wp-.5*m)<.25 and abs(wp.imag)<.25
        spacing = min(.12, .5*epsilon(chi)) if near_zdm else .12
        if ((abs(w-wp)>0.37*spacing and abs(w-wp)>0.55*abs(wp-ws[-1])) or
                w.real<=0 or w.imag>=0 or abs(a-ap)>1.):
            raise ArithmeticError(f"Continuation correction exceeds step guard, prediction={wp}/{ap}, root={w}/{a}")
    except ArithmeticError:
        if level>=10:
            raise
        mid=.5*(ts[-1]+t)
        step(l,m,n,mid,history,level+1)
        return step(l,m,n,t,history,level+1)
    history.append((t,w,a))
    return w,a,N,diff


def generate(task):
    l,m,n=task
    path=DATA/f"qnm_{l}{m}{n}.csv"
    with (DATA/'spin_grid.csv').open() as h:
        grid=[(float(r["chi"]),float(r["eps"])) for r in csv.DictReader(h)]
    rows=[]
    w,a=schwarzschild(l,n)
    history=[(0.,w,a)]
    for chi,eps in grid:
        if chi==0:
            N=900
            wlo,_=solve(l,m,n,chi,w,a,N=N//2)
            diff=abs(wlo-w)
        else:
            t=math.asin(chi)
            w,a,N,diff=step(l,m,n,t,history)
        rr=abs(residual(w,a,chi,m,n,N))
        ar=abs(angular_residual(chi*w,a,m,l-max(abs(m),abs(SPIN))))
        rows.append((chi,eps,w.real,w.imag,a.real,a.imag,N,diff,rr,ar))
    stage=path.with_suffix(".csv.part")
    with stage.open("w",newline="") as h:
        writer=csv.writer(h)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    stage.replace(path)
    return (l,m,n,w,N,max(x[7] for x in rows))


def all_tasks():
    # Prioritise the named resonances and the parent modes.
    jobs=[(l,m,n) for l in range(2,7)
          for m in (range(-l,l+1) if l<=4 else [-4,-2,0,2,4])
          for n in range(4)]
    return sorted(jobs,key=lambda z:(z[:2]!=(2,2), z[1] not in (2,4,0,-2),z[0],z[1],z[2]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--missing",action="store_true")
    p.add_argument("--mode",type=int,nargs=3)
    cmd=p.parse_args()
    jobs=[tuple(cmd.mode)] if cmd.mode else all_tasks()
    if cmd.missing:
        jobs=[j for j in jobs if not (DATA/f"qnm_{j[0]}{j[1]}{j[2]}.csv").exists()]
    failed=False
    if cmd.workers==1:
        for j in jobs:
            try: print(generate(j),flush=True)
            except Exception as error:
                failed=True
                print("FAILED",j,repr(error),flush=True)
    else:
        with ProcessPoolExecutor(cmd.workers) as pool:
            futures={j:pool.submit(generate,j) for j in jobs}
            for j,f in futures.items():
                try: print(f.result(),flush=True)
                except Exception as error:
                    failed=True
                    print("FAILED",j,repr(error),flush=True)
    if failed:
        raise SystemExit(1)
