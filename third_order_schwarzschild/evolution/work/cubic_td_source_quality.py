"""Numerical source convergence and overlap checks without any target strain input."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
import numpy as np
from numpy.polynomial import chebyshev as cheb, polynomial as poly
from scipy.fft import dct

from cubic_td_source import DATA, Source, read_endpoints, radial_fields, horizon_pen


def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


def differences():
    rows=[]
    for ell in (2,6):
        refname=f"cubic_td_source_{ell}{ell}_N96_smooth.npz"
        ref=np.load(DATA/refname)
        x=ref["sigma"]
        for name in sorted(DATA.glob(f"cubic_td_source_{ell}{ell}_N*.npz")):
            d=np.load(name)
            co=dct(d["R"][::-1],type=1)/(len(d["R"])-1)
            co[[0,-1]]*=.5
            delta=cheb.chebval(2*x-1,co)-ref["R"]
            w=np.argmax(abs(delta))
            rows.append(dict(ell=ell,file=name.name,comparison=refname,
                        max_abs_source=float(abs(delta[w])),sigma_at_max=x[w],
                        rms_source=float(np.linalg.norm(delta)/np.sqrt(len(delta))),
                        abs_contact=float(abs(d["contact"]-ref["contact"]))))
    write(DATA/"cubic_td_source_convergence.csv",rows)


def overlaps():
    rows=[]
    h,s=read_endpoints(DATA/"quad_td_projected_endpoints.csv",96,"median")
    x=np.array([.029,.032,.036,.03806,.04,.04457,.048,.052,.058,.07,.09,.12])
    for ell in (2,6):
        stage=radial_fields.Stage(h if ell==2 else {(4,4):h[4,4]})
        source=Source(ell,stage,s)
        outer=poly.polyval(x,source.outer)+horizon_pen(x,source.k)
        base=source(x,points=28,step=.26,scri_cut=.001,blend_half_width=0)
        for n,step in ((36,.29),(40,.38),(32,.16)):
            v=source(x,points=n,step=step,scri_cut=.001,blend_half_width=0)
            for xi,a,b,z in zip(x,base,v,outer):
                rows.append(dict(ell=ell,sigma=xi,circle_points=n,radius_fraction=step,
                                 R_re=b.real,R_im=b.imag,abs_vs_28_point_circle=abs(a-b),
                                 abs_vs_unswitched_outer_expansion=abs(z-b)))
    write(DATA/"cubic_td_source_overlap.csv",rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--overlap",action="store_true")
    args=parser.parse_args()
    differences()
    if args.overlap: overlaps()
