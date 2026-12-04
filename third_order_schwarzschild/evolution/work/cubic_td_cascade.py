"""The homogeneous 440 transient in the real quadratic 44 evolution.

Add its *physical bilinear gravitational drive* to the projected cubic one.
The extra 22 product carries the mirror 220. The extra 66 carries the 220.
The coefficients correspond to a unit spherical 440 *strain*; B440 below is
separately measured on unconstrained, zero-data second-order real evolutions.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
from pathlib import Path
import numpy as np
from numpy.polynomial import polynomial as pol
from scipy.signal import lfilter
from evolution_td import RWZGrid,W220,parent_coefficients
from quadratic_td_run import qnms
from quadratic_td_sources import DATA

sys.path.insert(0,str(Path(__file__).resolve().parent/"cubic_tensor"))
from lower_operator import cross_source_series,complex_pair


def free_parent_440(w,depth=1400):
    """Axial minimal Leaver series followed by the polar Darboux map."""
    rho=-2j*w
    ell=4
    j=np.arange(depth+1)
    up=(j+1)*(j+1+2*rho)
    mid=-(2*j*j+(8*rho+2)*j+8*rho*rho+4*rho+ell*(ell+1)-3)
    low=(j+2*rho)**2-4
    ratio=np.zeros(depth+1,complex)
    ratio[-1]=1-np.sqrt(-4j*w/depth)+(-.75-4j*w)/depth
    for n in range(depth,0,-1):
        ratio[n-1]=-low[n]/(mid[n]+up[n]*ratio[n])
    rw=np.r_[1,np.cumprod(ratio[:-1])]
    rw/=rw.sum()
    lam=(ell-1)*(ell+2)/2
    kappa=lam*(lam+1)/3
    delta=lfilter([0,3,-6,3],[2*lam+3,-3],rw)
    beta=np.array([-1,4,-2])
    zero=np.convolve([2*kappa,0,0]+2j*w*beta,rw)[:depth+1]
    der=np.convolve([0,1,-2,1],pol.polyder(rw))[:depth+1]
    parent=(delta+zero+der)/(2*kappa+2j*w)
    return parent/parent.sum()


def fit440():
    poles=qnms(4)
    out=[]
    for N in (64,80):
        d=np.load(DATA/f"quad_td_retarded_fields_N{N}.npz")
        for t0 in (8,12,16,20):
            mask=(d["t"]>=t0)&(d["t"]<=t0+40)
            t=d["t"][mask]-t0
            for n in (3,4,5):
                for offset in (False,True):
                    frequencies=np.r_[-1j*2*W220,-1j*poles[:n],1j*poles[:n].conj()]
                    if offset:
                        frequencies=np.r_[frequencies,-.035,-.08]
                    X=np.exp(frequencies*t[:,None])
                    scale=np.linalg.norm(X,axis=0)
                    v=d["strain_44"][mask]
                    co=np.linalg.lstsq(X/scale,v,rcond=2e-13)[0]/scale
                    B=co[1]*np.exp(-frequencies[1]*t0)
                    out.append(dict(N=N,t0=t0,t1=t0+40,pairs=n,tail=offset,
                                    B_re=B.real,B_im=B.imag,relres=np.linalg.norm(X@co-v)/np.linalg.norm(v)))
    with (DATA/"cubic_td_cascade_B440_fits.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=out[0]);writer.writeheader();writer.writerows(out)
    chosen=np.array([complex(r["B_re"],r["B_im"]) for r in out if r["t0"]>=12 and r["pairs"]>=4])
    B=np.median(chosen.real)+1j*np.median(chosen.imag)
    return poles[0],B,np.max(abs(chosen-B))


def main():
    w4,B,spread=fit440()
    q4=free_parent_440(w4)
    check=RWZGrid(48,4)
    u=pol.polyval(1-check.sigma,q4)
    state=np.r_[u,-1j*w4*u]
    gerr=max(abs(check.generator@state+1j*w4*state))
    if gerr>1e-8: raise ArithmeticError(f"440 linear seed residual {gerr}")
    for ell in (2,6):
        positive=ell==6
        p=parent_coefficients()
        signed=p if positive else p.conjugate()
        w=w4+(W220 if positive else -W220.conjugate())
        source,cfg,hor,sc=cross_source_series(ell,signed,q4)
        norm=np.sqrt((ell-1)*ell*(ell+1)*(ell+2))/2
        tt0,tt1=map(complex_pair,(cfg["tt0"],cfg["tt1"]))
        parent_product=1/np.sqrt(6*90)
        if abs(norm*parent_product-tt1)>2e-14 or max(hor,sc)>1e-7:
            raise ArithmeticError(f"Cross normalization/cancellation error {norm*parent_product-tt1,hor,sc}")
        for N in (48,64,80,96):
            g=RWZGrid(N,ell)
            R=2*parent_product*pol.polyval(1-g.sigma,source)
            np.savez_compressed(DATA/f"cubic_td_cascade_{ell}{ell}_N{N}.npz",sigma=g.sigma,R=R,
                                w=w,contact=tt0/norm,B440=B,B440_spread=spread,ell=ell,
                                W440=w4,seed_residual=gerr,source_cancellation=max(hor,sc))
        print(ell,"B440",B,"spread",spread,"w",w,"contact",tt0/norm,"seed residual",gerr)


if __name__=="__main__":
    main()
