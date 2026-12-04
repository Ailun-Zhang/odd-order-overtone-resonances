"""Compare ingoing Taylor continuation with time-domain radial data and scri.

All master values in the output CSV are per unit first-order Bondi strain.
The outgoing Taylor series fixes its constant to one endpoint measurement.
The horizon extension uses solely the other endpoint, and no exterior matching.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
from pathlib import Path
from math import factorial

import numpy as np
from numpy.polynomial import polynomial as pol

from cubic_td_source import DATA, read_endpoints, radial_fields


def asymptotic(mode,scri,count=15):
    a,b,c=[radial_fields.rescale_polynomial(v,1,-1) for v in (mode.a,mode.b,mode.c)]
    b=-b
    a[:2]=0 # double characteristic zero, exactly
    # Form only the required low-order Taylor coefficients at scri.
    rhs=[]
    derivative=mode.rhs
    for k in range(count):
        rhs.append((-1)**k*sum(derivative)/factorial(k))
        derivative=pol.polyder(derivative)
    co=np.zeros(count+1,complex)
    co[0]=scri
    for k in range(count):
        val=rhs[k]
        for order,op in enumerate((c,b,a)):
            for j,v in enumerate(op):
                i=k+order-j
                if order<=i<=k:
                    val-=v*co[i]*(1,i,i*(i-1))[order]
        co[k+1]=val/((k+1)*b[0])
    return co


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--endpoints",type=Path,default=DATA/"quad_td_projected_endpoints.csv")
    p.add_argument("--lower-order",type=int,default=72)
    p.add_argument("--tag",default="")
    args=p.parse_args()
    horizon,scri=read_endpoints(args.endpoints,args.lower_order,"median")
    rows=[]
    prepared=np.load(DATA/"quad_td_prepared_fields_N80.npz")
    for key,H in horizon.items():
        l,m=key
        mode=radial_fields.LowerMode(key,H)
        co=asymptotic(mode,scri[key])
        def record(test,x,v,u):
            rows.append(dict(ell=l,m=m,test=test,sigma=x,
                             outward_re=v.real,outward_im=v.imag,
                             independent_re=u.real,independent_im=u.imag,
                             abs_diff=abs(u-v)))
        for x in (.04,.03,.02,.012,.009,.008):
            u=mode.amplitude(1-x)[0]
            record("horizon_vs_scri_asymptotic_15",x,u,pol.polyval(x,co))
        idx=prepared["sigma"]>=.008
        for x,u in zip(prepared["sigma"][idx],prepared[f"u0_{l}{m}"][idx]/6):
            record("horizon_vs_prepared_td_grid",x,mode.amplitude(1-x)[0],u)
        print(key,"scri-overlap diff",rows[-np.count_nonzero(idx)-1]["abs_diff"],
              "full radial vs prepared max",max(r["abs_diff"] for r in rows if
              r["ell"]==l and r["m"]==m and r["test"]=="horizon_vs_prepared_td_grid"))
    with (DATA/f"cubic_td_closure_N{args.lower_order}{args.tag}.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader();w.writerows(rows)


if __name__=="__main__":
    main()
