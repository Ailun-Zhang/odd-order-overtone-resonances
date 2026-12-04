"""Independent Green identity for the direct, decaying slope exchange.

K-=exp(-tau)(d_tau+(x-1)d_x). Its action on the regular smooth parent is
(2-s0)h1, for the horizon-unit Hertz fields. At fixed primed weights the
particular for -G2(L_- gamma,h) is L_- v0-(2-s0)v1. Verify its signed
surface flux against the directly evaluated mixed Einstein tensor.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
from gravity_controls import Grid,WORK,ETA,BETA,P,K2,calibrate,symp,time_reverse,metric,reflect,add,times,duals,pair,einstein
from fields import correction,matrix,data
import numpy as np
from scipy import special


def lower(h,x):
    f,d,dd = h
    k = np.array([1.,x-1,0.,0.])
    dk = np.zeros((4,4))
    dk[:,0],dk[1,1] = -k,1.
    ddk = np.zeros((4,4,4))
    ddk[0],ddk[1,1,0] = -dk,-1.
    val = np.einsum("k,nkij->nij",k,d)+dk.T@f+f@dk
    deriv = np.einsum("kb,nkij->nbij",dk,d)+np.einsum("k,nbkij->nbij",k,dd)+dk.T@d+d@dk
    for j in range(4):
        deriv[:,j] += ddk[j].T@f+f@ddk[j]
    return val,deriv


def values(x,cal):
    g = Grid(x,42)
    xx,mu,st = g.coord
    gamma = correction(xx,mu,st,ETA)
    dk = [[-1,0,0,0],[-(xx-1),1,0,0],[0,0,0,0],[0,0,0,0]]
    D = matrix(lambda i,j:(xx-1)*gamma[i][j].derivative(0)+
               sum(dk[b][i]*gamma[b][j]+dk[b][j]*gamma[i][b] for b in range(4)))
    slope = data(D,-1,0,g.count)
    src = -einstein(g.bg,slope,g.h)[3]
    _,v = metric(g,0)
    _,v1 = metric(g,1)
    lv = lower(add(v,times(BETA,reflect(v))),x)
    daughter = times(2-P-2j,add(v1,times(BETA,reflect(v1))))
    part = tuple(a-b for a,b in zip(lv,daughter))
    norm = P/K2
    return norm*(pair(duals(g,0),src)@cal),norm*(np.array([symp(g,part,b) for b in time_reverse(g)])@cal)


def run():
    primary = dict(np.load(WORK/"gravity_primary_metrics.npz"))
    cal,_,_ = calibrate(primary,17,44,6)
    with (WORK/"slope.csv").open("w",newline="") as f:
        out = csv.writer(f)
        out.writerow("lo hi radial_nodes volume surface_difference absolute_error".split())
        for lo,hi in ((2.,4.),(4.,8.)):
            surf = values(hi,cal)[1]-values(lo,cal)[1]
            for order in (7,12):
                t,w = special.roots_legendre(order)
                vol = (hi-lo)/2*sum(wj*values(lo+(z+1)*(hi-lo)/2,cal)[0] for z,wj in zip(t,w))
                row = lo,hi,order,vol,surf,abs(vol-surf)
                print(*row)
                out.writerow(row)


if __name__ == "__main__":
    run()
