"""Apply the production scri fits to controls and a complex-parent RK rerun."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
from threadpoolctl import threadpool_limits
from causal_fit import manufactured,MIXED,design
from quadratic_td_sources import rhs_and_observable
from evolution_td import RWZGrid,W220
from measure_cubic import DATA,write,interpolate_source
from ringdown_fit import temporal_filter
from shift_filters import weights,apply


def analytic(g,q):
    f=manufactured(g.sigma)["R"]
    if q:
        x=g.sigma
        b=np.zeros_like(x);d=b.copy();dd=b.copy()
        b[1:]=np.exp(-q/x[1:])
        d[1:]=q*b[1:]/x[1:]**2
        dd[1:]=d[1:]*(q/x[1:]**2-2/x[1:])
        # The additional spatial term vanishes at scri to every order.
        f+=(.12+.08j)/np.sqrt(6)*(g.p*dd+(g.pp-4j*MIXED*g.b)*d+
                               (-g.vbar+8j*MIXED*x+16*MIXED**2*(1+x))*b)
    return f


def main():
    t=np.round(.1*np.arange(901),10)
    records=[]
    for test,ell,w in (("quadratic44",4,2*W220),("same_sign66",6,3*W220),
                       ("manufactured",2,MIXED),("flat_0.71",2,MIXED),
                       ("flat_0.12",2,MIXED),("explicit_complex_seed",2,MIXED)):
        explicit=test.startswith("explicit")
        for order in ((64,80) if explicit else (64,80,112,136)):
            grid=RWZGrid(order,ell)
            factor=np.sqrt((ell-1)*ell*(ell+1)*(ell+2))/2
            if test=="quadratic44":
                R,contact,factor=rhs_and_observable(4,4,grid.sigma)
                exact=.153122626964-.010443911003j
            elif test in ("same_sign66","explicit_complex_seed"):
                with np.load(DATA/f"cubic_td_source_{11*ell}_N80_real.npz") as dat:
                    R=interpolate_source(dat,grid.sigma)
                    contact=factor*complex(dat["contact"])
                exact=.040344314019-.006534012981j if ell==6 else complex(np.nan,np.nan)
            else:
                R=analytic(grid,0 if test=="manufactured" else float(test.split("_")[1]))
                contact=0;exact=.12+.08j
            amp=.83+.31j if explicit else 1.
            product=(abs(amp)**2*amp if ell==2 else amp**(2 if ell==4 else 3))
            opts=dict(method="dop853",rtol=1e-13,atol=6e-16,max_step=.04) if explicit else {}
            g1=RWZGrid(order,2);parent=g1.parent()*amp
            a1=g1.evolve(t,initial=(parent,-1j*W220*parent),**opts)
            h=factor*grid.evolve(t,drive=(product*R,-1j*w),**opts)+contact*product*np.exp(-1j*w*t)
            for typ,degree,lag in (("ridge",16,2.),("ridge",18,2.5),("chebyshev",12,2.5),
                                  ("chebyshev",12,3.),("chebyshev",14,2.5),("chebyshev",14,3.)):
                if typ=="ridge":
                    co,_,_=weights(w,ell,lag,degree,1e-8)
                    tf,y=apply(t,h,lag,co)
                else:
                    tf,y=temporal_filter(t,h,w,degree,lag)
                for start in (8,10,12,14,16):
                    for span in (18,24,30):
                        basis,inv,_,_,det=design(w,ell,span,4,12.,0,2,(),.1)
                        ix=start*10;sl=slice(ix,ix+len(basis))
                        if len(y[sl])<len(basis):continue
                        e1=np.exp(-1j*W220*t[sl])
                        ahat=np.vdot(e1,a1[sl])/np.vdot(e1,e1)
                        norm=abs(ahat)**2*ahat if ell==2 else ahat**(2 if ell==4 else 3)
                        z=inv[-1]@y[sl]*np.exp(1j*w*start)/(det*norm)
                        records.append(dict(test=test,N=order,start_M=start,span_M=span,
                            filter=typ,degree=degree,lag_M=lag,z_re=z.real,z_im=z.imag,
                            known_abs_error=abs(z-exact),parent_abs_error=abs(ahat-amp)))
    write("production_controls.csv",records)


if __name__=="__main__":
    with threadpool_limits(1): main()
