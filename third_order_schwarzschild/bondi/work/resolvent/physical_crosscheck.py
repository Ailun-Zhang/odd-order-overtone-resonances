"""Single-domain ultraspherical check of the candidate physical frozen response.

Independent radial discretization, interior node set and contour. The Einstein
forcing and field/strain conventions are shared with physical_scan.py.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import argparse
import csv
from physical_scan import (cc, parameters, POLES, DRIVE, source_samples, write, DATA)
from cut_contour import ContourResolvent
from multidomain import StrainObservable
from zerilli import nodal_to_cheb
import numpy as np


def run(angle,N,angular,ring_points,cut,tag,reuse):
    a=np.exp(1j*np.deg2rad(angle))
    sample=ContourResolvent(2,"even",N,a)
    sample.angle=angle
    if reuse:
        with (DATA/("resolvent_physical_source_"+tag+".csv")).open(encoding="utf-8") as stream:
            raw=list(csv.DictReader(stream))
        assert len(raw)==N+1 and float(raw[0]["theta_deg"])==angle
        values=np.array([complex(float(r["S_regular_re"]),float(r["S_regular_im"])) for r in raw])
    else:
        values=source_samples(sample,angular,ring_points,.34,cut,.15,None,tag)
    coefficients=nodal_to_cheb(values*sample.weight)
    rows=[]
    for field_order in (N,N+64,2*N+64):
        g=ContourResolvent(2,"even",field_order,a)
        B=g.weighted_chebyshev_rhs(coefficients)
        obs=StrainObservable(g,parameters()[1])
        z=obs.outgoing(DRIVE,B)
        for n,p in enumerate(POLES):
            R=obs.algebraic_residue(p,B)
            h=R/(DRIVE-p)
            rows.append(dict(source_run=tag,source_N=N,field_N=field_order,angle_deg=angle,n=n,
                             interpretation=("unresolved_field_tail" if field_order==N else
                                             "fixed_prescription_candidate_crosscheck_required"),
                             **cc("z",z),**cc("R",R),**cc("pole_at_drive",h),
                             **cc("regular_at_drive",z-h),F=abs(h)/(abs(h)+abs(z-h))))
    write("physical_ultraspherical_"+tag,rows)
    print(tag,z,complex(rows[-2]["R_re"],rows[-2]["R_im"]),rows[-2]["F"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--angle",type=float,default=61.)
    parser.add_argument("--order",type=int,default=112)
    parser.add_argument("--angular",type=int,default=12)
    parser.add_argument("--points",type=int,default=28)
    parser.add_argument("--cut",type=float,default=.015)
    parser.add_argument("--tag",default="ultra61")
    parser.add_argument("--reuse",action="store_true",help="Read an existing identical source sampling run")
    p=parser.parse_args()
    run(p.angle,p.order,p.angular,p.points,p.cut,p.tag,p.reuse)
