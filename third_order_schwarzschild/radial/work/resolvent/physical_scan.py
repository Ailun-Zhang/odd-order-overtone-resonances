"""Schwarzschild cubic strain scan for the fixed regular source in frozen_source.py.

Sampling and transfer are split so numerical changes in endpoint expansions
can be evaluated without redoing any frequency solves or expensive interior
Einstein tensors. Each run writes its sampled spatial source and diagnostics.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import argparse
import csv
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))

import numpy as np
from numpy.polynomial.polynomial import polyval

from frozen_source import cauchy_value,horizon_series,scri_series,parameters
from multidomain import MultiDomain,StrainObservable
from scan import complex_columns as cc, frequency_scan

DATA=HERE.parents[1]/"data"
POLES=np.array([.37367168441804184-.08896231568893570j,
                .34671099687916346-.27391487529123480j,
                .3010534546123664-.4782769832230704j])
DRIVE=2*POLES[0]-POLES[0].conjugate()
BOUNDS=(0.,.015,.035,.070,.14,.27,.48,.70,.85,1.)


def write(name,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with (DATA/("resolvent_"+name+".csv")).open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,keys);writer.writeheader();writer.writerows(rows)


def source_samples(g,angular,points,step,cut,hor_cut,scri_terms,tag):
    # At shared endpoints the force is unnecessary for matching. Values are
    # still evaluated once and stored for inspection and reconstruction.
    H=horizon_series(angular=angular)
    cache={}
    values=[];rows=[]
    for t,sigma in zip(g.t,g.sigma):
        if t not in cache:
            y=1-sigma
            if abs(y)<hor_cut:
                val=polyval(y,H)
                method="horizon_series"
            elif abs(sigma)<cut:
                val=scri_series(sigma,terms=scri_terms)
                method="scri_series"
            else:
                val=cauchy_value(y,angular=angular,points=points,step=step)
                method="interior_cauchy"
            cache[t]=(val,method)
        z,method=cache[t];values.append(z)
        rows.append(dict(t=t,theta_deg=g.angle,degree=g.order,angular=angular,
                         ring_points=points,ring_radius_fraction=step,method=method,
                         scri_cut=cut,horizon_cut=hor_cut,**cc("sigma",sigma),**cc("S_regular",z)))
    write("physical_source_"+tag,rows)
    return np.asarray(values)


def solve(tag,angle,degree,angular,points,step,cut,hor_cut,scri_terms,full,reuse=False):
    g=MultiDomain(angle=angle,degree=degree,boundaries=BOUNDS)
    if reuse:
        with (DATA/("resolvent_physical_source_"+tag+".csv")).open(encoding="utf-8") as stream:
            rows=list(csv.DictReader(stream))
        expect=dict(theta_deg=angle,degree=degree,angular=angular,ring_points=points,
                    ring_radius_fraction=step,scri_cut=cut,horizon_cut=hor_cut)
        if len(rows)!=len(g.t) or any(float(rows[0][k])!=v for k,v in expect.items()):
            raise ValueError("Saved source does not match this contour and sampling prescription")
        vals=np.array([complex(float(r["S_regular_re"]),float(r["S_regular_im"])) for r in rows])
    else:
        vals=source_samples(g,angular,points,step,cut,hor_cut,scri_terms,tag)
    B=g.source_rhs(vals)
    _,D,_=parameters()
    obs=StrainObservable(g,D)
    resp=obs.outgoing(DRIVE,B)
    rows=[]
    transfers=g.source_functionals(DRIVE,POLES)
    for n,p in enumerate(POLES):
        R=obs.algebraic_residue(p,B)
        delta=DRIVE-p
        pole=R/delta
        regular=resp-pole
        row=dict(tag=tag,ell=2,theta_deg=angle,degree=degree,angular=angular,
                 ring_points=points,ring_radius_fraction=step,scri_cut=cut,horizon_cut=hor_cut,
                 interpretation="fixed_prescription_candidate_crosscheck_required",
                 n=n,**cc("drive",DRIVE),**cc("omega_pole",p),**cc("strain_contact_D",D),
                 **cc("z_physical",resp),**cc("algebraic_R",R),
                 **cc("pole_at_drive",pole),abs_pole_at_drive=abs(pole),
                 **cc("remainder_at_drive",regular),
                 pole_fraction=abs(pole)/(abs(pole)+abs(regular)),
                 nodal_uniform_source_error_to_abs_R_bound=np.sqrt(6)*sum(abs(transfers[n+1])),
                 nodal_uniform_source_error_to_abs_drive_bound=np.sqrt(6)*sum(abs(transfers[0])))
        rows.append(row)
    for row in rows:
        row["selectivity_relative_to_n1"]=row["abs_pole_at_drive"]/rows[1]["abs_pole_at_drive"]
    write("physical_transfer_"+tag,rows)
    print(tag,"physical",resp,"R",complex(rows[1]["algebraic_R_re"],rows[1]["algebraic_R_im"]),
          "F",rows[1]["pole_fraction"],"gain",rows[1]["nodal_uniform_source_error_to_abs_drive_bound"],
          flush=True)
    if full:
        samples,fits,neighbors=frequency_scan(obs,B,POLES,DRIVE,"regularized_gravitational_cubic")
        for row in (*samples,*fits,*neighbors):
            row["source_run"]=tag
            row["contour_angle_deg"]=angle
            row["interpretation"]="fixed_prescription_candidate_crosscheck_required"
            # The public scan uses generic master labels, renamed for nonlinear strain.
            for k in list(row):
                if "z_master" in k or "test_only" in k:
                    row[k.replace("z_master","z_strain").replace("_test_only","")]=row.pop(k)
        write("physical_scan_"+tag,samples)
        write("physical_fit_"+tag,fits)
        write("physical_selectivity_"+tag,neighbors)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",required=True)
    parser.add_argument("--angle",type=float,default=62)
    parser.add_argument("--degree",type=int,default=16)
    parser.add_argument("--angular",type=int,default=10)
    parser.add_argument("--points",type=int,default=24)
    parser.add_argument("--step",type=float,default=.35)
    parser.add_argument("--cut",type=float,default=.016)
    parser.add_argument("--hor-cut",type=float,default=.13)
    parser.add_argument("--scri-terms",type=int)
    parser.add_argument("--full",action="store_true")
    parser.add_argument("--reuse",action="store_true",help="Recompute transfer using an identical saved source")
    a=parser.parse_args()
    solve(a.tag,a.angle,a.degree,a.angular,a.points,a.step,a.cut,a.hor_cut,a.scri_terms,a.full,a.reuse)
