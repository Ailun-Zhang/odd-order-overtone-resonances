"""Sample the prescribed physical cubic forcing on a disk about the regular horizon.

Each evaluation point is surrounded by its own small Cauchy circle. All radial
derivatives in the Einstein tensor are evaluated spectrally on that local
circle. Averaging returns the forcing at its center. A separate DFT on the
larger circle extracts the horizon Taylor coefficients. This avoids different
derivatives sharing a poorly resolved pole on the large circle.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
from functools import lru_cache
from pathlib import Path
import sys
import time

import numpy as np
from scipy.linalg import solve_banded

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from phase_source import Grid
from frozen_source import regular_on_grid, parameters
from coupled_metric import DRIVE, DATA
from solve_quadratic import radial_coefficients, forced_master

POLE=.346710996879163-.273914875291235j


def samples(centers,n=24,step=.32,angular=9,batch=6):
    centers=np.asarray(centers,complex)
    phases=np.exp(2j*np.pi*np.arange(n)/n)
    k=np.fft.fftfreq(n,d=1/n)
    values=[]
    for first in range(0,len(centers),batch):
        sub=centers[first:first+batch,None]
        radius=step*np.minimum.reduce([abs(sub),abs(1-sub),1-abs(sub)])
        if radius.min()<=0:
            raise ValueError("This representation requires local Cauchy disks inside |y|<1")
        t=radius*phases
        def derivative(arr):
            arr=np.asarray(arr).reshape(-1,n)
            return (np.fft.ifft(np.fft.fft(arr,axis=1)*k,axis=1)/t).ravel()
        grid=Grid((sub+t).ravel(),derivative)
        vals=regular_on_grid(grid,angular=angular).reshape(-1,n).mean(axis=1)
        values.extend(vals)
    return np.asarray(values)


def cauchy_coefficients(radius,number,n,step,angular):
    ph=np.exp(2j*np.pi*np.arange(number)/number)
    v=samples(radius*ph,n=n,step=step,angular=angular)
    return np.fft.fft(v)/number, v


def main():
    p=argparse.ArgumentParser()
    p.add_argument("radius",type=float)
    p.add_argument("number",type=int)
    p.add_argument("--local",type=int,default=24)
    p.add_argument("--step",type=float,default=.3)
    p.add_argument("--angular",type=int,default=9)
    opts=p.parse_args()
    start=time.perf_counter()
    co,v=cauchy_coefficients(opts.radius,opts.number,opts.local,opts.step,opts.angular)
    file=DATA/f"quadratic_cubic_disk_{opts.radius}_{opts.number}_{opts.local}_{opts.step}_{opts.angular}.npz"
    np.savez_compressed(file,weighted=co,values=v,radius=opts.radius,number=opts.number,
                        local=opts.local,step=opts.step,angular=opts.angular)
    print(file.name,"seconds",round(time.perf_counter()-start,1),"range",max(abs(v)),
          "center coefficients",co[:4]/opts.radius**np.arange(4),flush=True)


if __name__=="__main__":
    main()
