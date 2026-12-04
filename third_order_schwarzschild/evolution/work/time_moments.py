"""Independent off-cut transfer check from damped moments of actual causal records.

All integrals use Re(s0)>0. Map the Schwarzschild cut s-plane into a disk
with the positive-real-part square root. Remove known linear poles from the
Taylor expansion before evaluation at the requested complex frequency.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
from pathlib import Path
import numpy as np
from numpy.polynomial import polynomial as pol
from scipy.integrate import newton_cotes
from threadpoolctl import threadpool_limits
from evolution_td import RWZGrid
from evolution_td_impulse_cubic import physical
from ringdown_fit import spectrum
from measure_cubic import write


def moments(t,y,sc,s0,k):
    # Coefficients in eta=z/z(sc), with z=(sqrt(s)-b)/(sqrt(s)+b*).
    b=np.sqrt(s0)
    zc=(np.sqrt(sc)-b)/(np.sqrt(sc)+b.conjugate())
    # s(eta)-s0 = sum_{j>=1} A_j eta^j.
    j=np.arange(1,k+1)
    shift=zc**j*(2*b*(b+b.conjugate())+(j-1)*(b+b.conjugate())**2)
    # e^{-t(s-s0)} series computed by the logarithmic derivative.
    columns=np.zeros((k+1,len(t)),np.clongdouble)
    columns[0]=1
    for h in range(1,k+1):
        columns[h]=-t/h*np.sum((j[:h]*shift[:h])[:,None]*columns[h-1::-1],axis=0)
    step=t[1]-t[0]
    if (len(t)-1)%8:
        raise ValueError("Use whole eight-interval quadrature panels")
    nc=newton_cotes(8,equal=1)[0]*step
    weights=np.tile(nc[:-1],(len(t)-1)//8)
    weights[8::8]+=nc[-1]
    weights=np.r_[weights,nc[-1]]
    f=columns @ (weights*np.exp(-s0*t)*y).astype(np.clongdouble)
    return f,b,zc


def deflate(f,b,zc,poles):
    """Truncated product coefficients in eta, target eta=1."""
    z=(np.sqrt(poles)-b)/(np.sqrt(poles)+b.conjugate())
    p=pol.polyfromroots(z/zc)
    g=np.convolve(p.astype(np.clongdouble),f)[:len(f)]
    return np.cumsum(g)/pol.polyval(1,p)


def run(args):
    rows=[]
    for src in args.sources:
        for order in args.orders:
            ell,sc,f,contact,fac=physical(src,order)
            g=RWZGrid(order,ell)
            t=np.arange(0.,320.01,.125)
            impulse=g.evolve(t,(0.,-f/g.mass))
            for a in (.15,.25,.4):
                for b in ((.37,.55,.75) if ell==2 else (1.,1.2,1.5)):
                    s0=a-1j*b
                    co,bb,zc=moments(t,impulse,sc,s0,26)
                    for count in (2,3,4,5):
                        poles=-1j*np.array(spectrum(ell,count))
                        z=contact+fac*deflate(co,bb,zc,poles)
                        for n in (6,8,10,12,14,16,18,20,22,24,26):
                            rows.append(dict(source=src,N=order,center_re=a,center_im=-b,
                                disk_radius=abs(zc),qnm_poles=count,degree=n,
                                z_re=float(z[n].real),z_im=float(z[n].imag),
                                last_increment=float(abs(z[n]-z[n-1]))))
    write(args.tag+".csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources",nargs="+")
    p.add_argument("--orders",nargs="+",type=int,default=[48,64])
    p.add_argument("--tag",default="time_moments")
    with threadpool_limits(1):
        run(p.parse_args())
