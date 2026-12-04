"""Independent local Einstein residuals after inserting the driven low multipoles.

Each radial Cauchy mean evaluates a real point in the exterior.  The field
is in the exterior areal (00) or axial h_t=0 (10) gauge.  Residuals below
come from the full tensor on the reconstructed metric, not from the two
algebraic relations used to obtain the metric components.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import numpy as np
from cubic_td_source import DATA
from coupled_metric import OMEGA,NU,metric_fields
from phase_source import (ring,quadrature,first_metric,background,ZERO,ORDERS,
                          einstein,projections,fourier_mode)


def main():
    rows=[]
    for r0 in (2.5,3.,4.,6.,10.):
        y=1-2/r0
        grid=ring(y,.22*min(y,1-y),40)
        r=grid.r
        u,w=quadrature(12)
        metric={ZERO:background(np.repeat(r,len(u)),np.tile(u,len(r))),
                (1,0):first_metric(grid,u,1),(0,1):first_metric(grid,u,-1)}
        g2=einstein(metric,ORDERS[:-1])[1,1]
        inputs={}
        for l in (0,1):
            q=projections(r,u,w,-g2,l,0)
            v=metric_fields(grid,(l,0),q,None,None)
            jets=[]
            for comp in v:
                d=grid.dr(NU,comp)
                jets.append([comp,d,grid.dr(NU,d)])
            h=fourier_mode(l,0,NU,np.asarray(jets),u)
            metric[1,1]=tuple(a+b for a,b in zip(metric[1,1],h)) if (1,1) in metric else h
            inputs[l]=q
        residual=einstein(metric,ORDERS[:-1])[1,1]
        for l,fields in ((0,("Qtt","Qtr","Qrr","Qb")),(1,("Pt","Pr"))):
            q=projections(r,u,w,residual,l,0)
            for f in fields:
                drive=inputs[l][f].mean(); err=q[f].mean()
                rows.append(dict(ell=l,r=r0,projection=f,forcing_re=drive.real,
                            forcing_im=drive.imag,residual_re=err.real,residual_im=err.imag,
                            relative_residual=abs(err)/max(abs(drive),1e-30)))
    with (DATA/"cubic_td_lowmode_residuals.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    gamma=-OMEGA.imag
    dm=abs(OMEGA)**2/(16*np.pi*gamma)
    dj=OMEGA.real/(8*np.pi*gamma)
    print("Maximum projected Einstein residual",
          {l:max(q["relative_residual"] for q in rows if q["ell"]==l) for l in (0,1)})
    print("Bondi M_B-M_f and J_B-J_f from paired parent news, per exp(-2gamma*u)",dm,dj)


if __name__=="__main__": main()
