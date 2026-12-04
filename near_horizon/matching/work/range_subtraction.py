"Interface cancellation of projection's specific E(lambda f v0) on two throat cuts."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
from functools import lru_cache

import numpy as np
from numpy.polynomial import Polynomial
from scipy import special

from axial_constraint import HERE,PROJECTION_DIR
from gravity_controls import Grid,metric,add,times,reflect,BETA,P,K2,calibrate,duals,pair,einstein,range_check
from gravity_mouth import exp_minus_tau


def main():
    with np.load(PROJECTION_DIR/"gravity_primary_metrics.npz") as f:
        prim=dict(f)
    lam=complex(prim["nj"])
    cal,_,_=calibrate(prim,17,44,6)
    @lru_cache(None)
    def fields(x):
        g=Grid(x,42)
        _,v=metric(g,0)
        particular=times(lam,exp_minus_tau(add(v,times(BETA,reflect(v)))))
        return g,duals(g,0),particular
    middle,end=192.,512.
    def integral(lo,hi,nodes,window=None):
        # Composite log radial quadrature keeps each piece analytic.
        u,wt=special.roots_legendre(nodes)
        dx=np.log(hi/lo)/2
        total=0j
        for t,w in zip(u,wt):
            x=lo*np.exp((1+t)*dx)
            g,L,(f,df,ddf)=fields(x)
            if window is not None:
                z=(x-middle)/(end-middle)
                a,b,c=[poly(z)/(end-middle)**k for k,poly in enumerate(window)]
                h=a*f
                dh=a*df
                dh[:,1]+=b*f
                ddh=a*ddf
                ddh[:,1]+=b*df
                ddh[:,:,1]+=b*df
                ddh[:,1,1]+=c*f
            else:
                h,dh,ddh=f,df,ddf
            src=einstein(g.bg,(h,dh,ddh))[1]
            total+=dx*x*w*(P/K2)*(pair(L,src)@cal)
        return total
    with (HERE/"range_subtraction.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow("Xcut stop polynomial_degree gauss inner_outward_flux outer_range_volume residual abs_relative".split())
        for poly in (Polynomial([1,0,0,-10,15,-6]),Polynomial([1,0,0,0,-35,84,-70,20])):
            window=[poly,poly.deriv(1),poly.deriv(2)]
            for X in (32.,128.):
                flux=range_check(X,cal,lam)[1]
                for n in (12,20):
                    vol=integral(X,middle,n)+integral(middle,end,n,window)
                    out.writerow((X,end,poly.degree(),n,flux,vol,flux+vol,abs(1+vol/flux)))
                    if n==20:
                        print(X,poly.degree(),flux,vol,"relative",abs(1+vol/flux))


if __name__=="__main__":
    main()
