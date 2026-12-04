"""Independent real-source/Taylor evaluation of the driven outgoing master.

The adjoint location at scri gives known polynomial moments of the smooth
endpoint Green distribution. Removing these moments before truncating the
horizon series makes it possible to bound the influence of late source
coefficients by comparing our multiple concentric Cauchy evaluations.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from pathlib import Path
import argparse
import csv
import sys

import numpy as np
from numpy.polynomial import polynomial as P
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.special import beta
from scipy.special import roots_legendre

from cubic_disk import DATA, DRIVE, HERE, POLE, samples
from frozen_source import horizon_series, scri_series, parameters
from nollert import nollert_ratio
from solve_quadratic import radial_coefficients


def moments(w,n=1250):
    """A^{-T}*1 converted from cleared RHS to moments against full compact source."""
    a,b,c,den=radial_coefficients(2,w)
    offsets={}
    for d,coef in enumerate((c,b,a)):
        for k,v in enumerate(coef):
            if not v:
                continue
            off=d-k
            cols=np.arange(max(0,off),min(n+1,n+1+off))
            coeff=cols*(cols-1) if d==2 else cols if d==1 else np.ones(len(cols))
            offsets[off]=offsets.get(off,0)+v*coeff
    tail=nollert_ratio(a,b,c,w,n,1)[0]
    offsets[0][-1]+=(a[1]*n+b[0])*(n+1)*tail
    mat=diags(list(offsets.values()),list(offsets.keys()),shape=(n+1,n+1),format='csc')
    weights=spsolve(mat.T.tocsc(),np.ones(n+1))
    return np.correlate(weights,den,mode='valid')/2


def adjoint_at_scri(w,order,loc):
    """Series of the adjoint kernel q at sigma=0, expressed as q=y^loc * P(sigma)."""
    # The formal transpose in sigma of L(w) is L(-w).
    a,b,c,status=radial_coefficients(2,-w)
    sigma=P.Polynomial([1.,-1.])
    aa,bb,cc=[P.Polynomial(v)(sigma).coef for v in (a,-b,c)]
    q=np.zeros(order+1,complex);q[0]=1/(4j*w)
    for k in range(order):
        v=0j
        for d,co in enumerate((cc,bb,aa)):
            for j,p in enumerate(co):
                idx=k+d-j
                if 0<=idx<=k:
                    v+=p*q[idx]*(idx*(idx-1) if d==2 else idx if d==1 else 1)
        q[k+1]=-v/(bb[0]*(k+1))
    # Remove the localization factor without altering the endpoint series to the requested order.
    local=P.polypow(np.array([1.,-1.]),loc)
    for j in range(1,len(q)):
        q[j]-=sum(q[j-k]*local[k] for k in range(1,min(j+1,len(local))))
    return q


def local_moments(w,order,loc,k):
    q=adjoint_at_scri(w,order,loc)
    return sum(q[j]*beta(k+loc+1,j+1) for j in range(len(q)))


def sample_real(degree,angular=9,local=22,step=.32,cut=.009):
    """Integrate the real source. Both analytic endpoint series are supplied upstream."""
    t,weights=roots_legendre(degree)
    y=(1+t)/2; weights=weights/2
    vals=np.empty(len(y),complex)
    at_h=y<.14
    at_s=1-y<cut
    vals[at_h]=P.polyval(y[at_h],horizon_series(.23,72,angular,24))
    vals[at_s]=scri_series(1-y[at_s])
    mask=~(at_h|at_s)
    vals[mask]=samples(y[mask],n=local,step=step,angular=angular)
    return y,weights,vals


def effective_weights(w,order,loc,src,y,weights,s,n=1250):
    """Taylor residual plus numerical integral of the known scri-local functional."""
    q=adjoint_at_scri(w,order,loc)
    direct=np.dot(y**loc*P.polyval(1-y,q)*weights,s)
    k=np.arange(len(src))
    exact=moments(w,n)[:len(k)]
    res=exact-local_moments(w,order,loc,k)
    return direct+np.cumsum(src*res),direct,res


def acquire():
    p=argparse.ArgumentParser()
    p.add_argument("degree",type=int);p.add_argument("--cut",type=float,default=.009)
    p.add_argument("--angular",type=int,default=9);p.add_argument("--local",type=int,default=22)
    p.add_argument("--step",type=float,default=.32)
    o=p.parse_args()
    grid,quad,data=sample_real(o.degree,o.angular,o.local,o.step,o.cut)
    np.savez_compressed(DATA/f"quadratic_cubic_real_{o.degree}_{o.cut}_{o.angular}.npz",
                        y=grid,weights=quad,values=data,angular=o.angular,cut=o.cut,local=o.local,step=o.step)
    print("sampled",o.degree,"max real source",max(abs(data)),flush=True)


if __name__=="__main__":
    acquire()
