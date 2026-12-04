"""Follow m=0 near-horizon candidates and test which side of the cut they occupy.

The outgoing square root is approached from Re(omega)>0. Evaluating a general
complex angular eigenproblem on its symmetry axis and retaining its roundoff
imaginary part would swamp the tiny cut discontinuity. On the imaginary axis
the angular parity-conjugation symmetry gives real A for the continued branch.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from pathlib import Path
import sys, csv, math
import numpy as np
from scipy.optimize import newton
from angular_check import ROOT, angular
sys.path.insert(0,str(ROOT/'work/solver'))
from leaver import residual

GRID = np.genfromtxt(ROOT/'data/spin_grid.csv',delimiter=',',names=True)


def values(l,k,ep,pred,depth,inv):
    a=math.sqrt((1-ep)*(1+ep))
    def fun(y):
        A=angular(l,0,-1j*a*ep*y,upper=16).real
        # The tiny real part selects the right lip without masking Im(F).
        return residual(complex(1e-140,-ep*y),A,a,0,inv,depth,eps=ep)
    def slope(y):
        h=1e-6
        return (fun(y+h).real-fun(y-h).real)/(2*h)
    y=newton(lambda y:fun(y).real,pred,fprime=slope,tol=1.0e-13)
    f=fun(y)
    return y,-f.imag/slope(y),f


def path(l,k):
    y=(l+k+1)/2
    prev=0.
    slope=0.
    rows=[]
    for row in GRID[::-1]:
        a,ep=float(row['chi']),float(row['eps'])
        if a<.975: break
        inv=max(0,l-2+k)
        while ep-prev>1e-14:
            step=min(.003,ep-prev)
            while True:
                trial=prev+step
                pred=y+slope*step
                try:
                    yc,_,_=values(l,k,trial,pred,850,inv)
                except (RuntimeError,ValueError,OverflowError):
                    yc=np.inf
                if np.isfinite(yc) and abs(yc-pred)<.07: break
                step*=.5
                if step<.00007: raise ValueError((l,k,a,prev,pred,yc))
            slope=(yc-y)/step
            prev=trial
            y=yc
        # The sign propagates exactly under every real Mobius transformation.
        # At the five tabulated spins also check the tail amplitude at high N.
        deep = a in (.975,.99,.999,.9999,.99999)
        depth=max(3500, int((9 if deep else 1.2)*(l+.5)**2/(ep*ep*y)))
        # Solve the real radial equation at an inexpensive depth first. Its
        # zero is well conditioned while only the outgoing imaginary tail
        # requires millions of terms at the smallest epsilon.
        y,dx1,f=values(l,k,ep,y,min(depth,16000),inv)
        A=angular(l,0,-1j*a*ep*y,upper=18).real
        def rad(y1,N):
            eig=angular(l,0,-1j*a*ep*y1,upper=18).real if y1!=y else A
            return residual(complex(1e-140,-ep*y1),eig,a,0,inv,N,eps=ep)
        h=1e-6
        deriv=(rad(y+h,min(depth,18000)).real-rad(y-h,min(depth,18000)).real)/(2*h)
        low,high=rad(y,depth),rad(y,2*depth)
        dx1,dx2=-low.imag/deriv,-high.imag/deriv
        rows.append([l,k,a,ep,y,ep*dx1,ep*dx2,depth,2*depth,
                     abs(high.real/deriv)*ep])
    return rows


if __name__=='__main__':
    with (ROOT/'data/axis_lateral.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['l','k','chi','eps','minus_Im_omega_over_eps',
                      'right_lip_Re_omega_est_N','right_lip_Re_omega_est_2N',
                      'N','N2','centerline_abs_Newton_shift_2N'])
        for l in range(2,7):
            for k in range(4):
                rows=path(l,k)
                out.writerows(rows)
                f.flush()
                vals=np.array(rows)
                print(l,k,len(rows),'positive side',sum(vals[:,6]>=0),
                      'endpoint',rows[0][6],flush=True)
