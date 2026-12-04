"""Published cross-coupling controls for positive-frequency L=2,3,4, m=0.

The same temporal-derivative source used for the retarded free fields acts
on independent vacuum eigenmodes. Fit spherical Bondi output and only then
compare to Bucciotti et al.'s published rounded amplitudes with Wigner m.
The primary reference is QuadraticQNM at 374d354 (QuadraticRatio.csv).
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from decimal import Decimal
import numpy as np
from numpy.polynomial import polynomial as pol
from scipy.signal import lfilter
from sympy.physics.wigner import wigner_3j
from threadpoolctl import threadpool_limits

from causal_cascade_run import exchange,rhs_tensor
from evolution_td import RWZGrid,W220
from quadratic_td_run import qnms,fit
from quadratic_td_sources import DATA
from quadratic_td_shoot import cc,write_csv


def linear_mode(l,w,depth=1400):
    j=np.arange(depth+1); rho=-2j*w
    up=(j+1)*(j+1+2*rho)
    mid=-(2*j*j+(8*rho+2)*j+8*rho*rho+4*rho+l*(l+1)-3)
    low=(j+2*rho)**2-4
    ratio=np.zeros(depth+1,complex)
    ratio[-1]=1-np.sqrt(-4j*w/depth)+(-.75-4j*w)/depth
    for n in range(depth,0,-1):
        ratio[n-1]=-low[n]/(mid[n]+up[n]*ratio[n])
    rw=np.r_[1,np.cumprod(ratio[:-1])];rw/=rw.sum()
    if l%2:
        return rw
    lam=(l-1)*(l+2)/2; kappa=lam*(lam+1)/3
    local=lfilter([0,3,-6,3],[2*lam+3,-3],rw)
    polar=(local+np.convolve([2*kappa,0,0]+2j*w*np.array([-1,4,-2]),rw)[:depth+1]
           +np.convolve([0,1,-2,1],pol.polyder(rw))[:depth+1])/(2*kappa+2j*w)
    return polar/polar.sum()


def main():
    results=[]; fits=[]
    t=np.arange(801)*.1
    for N in (64,80):
        target=RWZGrid(N,2)
        for l in (2,3,4):
            g=RWZGrid(N,l,"odd" if l%2 else "even")
            w2=qnms(l)[0]; w=w2+W220
            tt1=complex(*rhs_tensor(g,l,0)[1]["tt1"])
            # This seed makes the physical independent second parent's strain one.
            # The inherited-source API takes six times the actual free master.
            u=6*tt1*pol.polyval(1-g.sigma,linear_mode(l,w2))
            R,h,U=exchange(g,l,0,u,t,.012,6,(w2,u))
            curve=target.evolve(t,drive=(R[0],-1j*w))*np.sqrt(6)+h[0]*np.exp(-1j*w*t)
            amps=[]
            for start in (8,10,12,14,16,18,20):
                for span in (34,48):
                    for pairs in (3,4,5):
                        for tail in (2,3):
                            C,res,condition=fit(t,curve,-1j*w,qnms(2),start,start+span,pairs,tail)
                            amps.append(C)
                            fits.append(dict(N=N,L=l,start=start,end=start+span,pairs=pairs,
                                             tail=tail,**cc("measured",C),fit_residual=res,condition=condition))
            amps=np.array(amps)
            mid=np.median(amps.real)+1j*np.median(amps.imag)
            results.append(dict(N=N,L=l,**cc("measured",mid),fit_spread=max(abs(amps-mid)),
                                max_source_error_to_pure=np.max(abs(R-R[0]*np.exp(-1j*w*t[:,None]))),
                                max_TT_error_to_pure=max(abs(h-h[0]*np.exp(-1j*w*t))),
                                max_seed_error=np.max(abs(U-u*np.exp(-1j*w2*t[:,None])))))
    # Published reference numbers enter only in this comparison.
    with (DATA/"causal_cascade_published_ratios.csv").open(newline="") as f:
        catalog=list(csv.DictReader(f))
    keys="l,l1,l2,n1,n2,p,p1,p2,mirror1,mirror2".split(",")
    for r in results:
        l=r["L"]
        entry=next(row for row in catalog if [int(row[k]) for k in keys]==[2,2,l,0,0,0,0,l%2,0,0])
        angular=float(wigner_3j(2,l,2,2,0,-2))
        parts=[entry[k] for k in ("ReRatioNL","ImRatioNL")]
        ref=angular*complex(*map(float,parts))
        half_ulp=[.5*10**Decimal(v).as_tuple().exponent for v in parts]
        r.update(**cc("published",ref),angular=angular,published_rounding_radius=abs(angular)*np.linalg.norm(half_ulp),
                 abs_difference=abs(complex(r["measured_re"],r["measured_im"])-ref))
        print(r,flush=True)
    write_csv(DATA/"causal_cascade_catalog.csv",results)
    write_csv(DATA/"causal_cascade_catalog_fits.csv",fits)


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
