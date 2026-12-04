"""Deep checks for the other zero-damped quadratic winners and the 440 cubic."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import math
import sys
from pathlib import Path

import numpy as np

from near_extremal import (DATA, angular_value, complex_root, matched_nu,
                           shooting_residual)

sys.path.insert(0,str(Path(__file__).resolve().parent/"branches"))
from near_radial import seed, solve_x


def quadratics():
    # Include the fourth all-ZDM pairing that wins with the all-spin branch window.
    cases = [(1546,(2,1,3),+1,(4,1,0),(6,2,3)),
             (1552,(3,1,0),+1,(3,1,1),(6,2,2)),
             (1553,(3,1,0),+1,(3,1,2),(6,2,3)),
             (3685,(4,3,0),-1,(2,1,3),(6,2,1))]
    labels = {j for _,a,_,b,t in cases for j in (a,b,t)}
    with (DATA/"deep_quadratic_winners.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow("product_id eps Re_Delta Im_Delta q Re_C1 Im_C1 Re_C2_eff Im_C2_eff max_inversion_shift_x".split())
        for e in np.geomspace(1.e-6, .001, 19):
            chi=math.sqrt((1-e)*(1+e))
            x,changes={},[]
            for j in labels:
                l,m,k=j
                guess=seed(*j)
                depth=67200 if (l,m)==(4,3) else (8400 if (l,m)==(2,1) else 2100)
                q,_,_=solve_x(*j,chi,e,guess,depth)
                qp,_,res=solve_x(*j,chi,e,q,2*depth,inversion=k+1)
                assert abs(qp-q)<2e-9 and res<1e-7 and abs(qp-guess)<.10,(j,e,qp-q,res)
                changes.append(abs(qp-q))
                x[j]=qp
            for pid,a,sign,b,t in cases:
                orient=lambda z: z if sign>0 else -z.conjugate()
                # The common chi*m/2 piece cancels identically under m addition.
                v=x[a]+orient(x[b])-x[t]
                c1=seed(*a)+orient(seed(*b))-seed(*t)
                second=(v-c1)/e
                out.writerow([pid,e,e*v.real,e*v.imag,abs(v/x[t].imag),
                              c1.real,c1.imag,second.real,second.imag,max(changes)])


def diagonal():
    d=np.sqrt(7*4**2/4-2.25-angular_value(4,4,2).real)
    with (DATA/"deep_440_cubic.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow("eps Re_Delta Im_Delta q Re_matched Im_matched abs_Delta_over_eps_variation".split())
        for e in (.00447212477463554,1e-4,1e-6,1e-8,1e-10):
            match = np.array([matched_nu(e,4,d,n)[0] for n in (0,1)])
            det=lambda z: ((z[0]-z[1])+(z[0]-z[0].conjugate()))/2
            vals=[]
            for xm,ray,tol in [(.85,35.,1.2e-12),(1.15,40.,2.5e-13)]:
                ns=np.array([complex_root(
                    lambda v: shooting_residual(4,4,e,v,xm=xm,ray=ray,tol=tol),
                    z,2e-7) for z in match])
                vals.append(det(ns))
            v=vals[-1]
            out.writerow([e,e*v.real,e*v.imag,2*abs(v/ns[1].imag),
                          e*det(match).real,e*det(match).imag,abs(vals[1]-vals[0])])


if __name__=="__main__":
    quadratics()
    diagonal()
