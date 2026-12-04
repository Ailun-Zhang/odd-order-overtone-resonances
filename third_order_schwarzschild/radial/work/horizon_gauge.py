"""Independently infer the raw cubic horizon pole from an ingoing areal monopole gauge."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import numpy as np
from numpy.polynomial import polynomial as pol
from phase_source import ring, quadrature, first_metric, background, ZERO, ORDERS, einstein, projections
from frozen_source import parameters
from coupled_metric import OMEGA, NU, write_table
from radial_fields import channel


def check(radius,n,angular):
    g=ring(0.,radius,n)
    r=g.r; y=g.y; x=1-y; cap=4+3*x
    u,wt=quadrature(angular)
    met={ZERO:background(np.repeat(r,len(u)),np.tile(u,len(r))),
         (1,0):first_metric(g,u,1),(0,1):first_metric(g,u,-1)}
    G=einstein(met,ORDERS[:-1])
    q=projections(r,u,wt,-G[1,1],0,0)
    s=-1j*NU
    C=-r*q["Qtr"]/(y*s)
    B=r*(q["Qrr"]+y*y*C/r**2)/(2*s*y)
    # A'=y² C retains the areal-radius perturbation and allows an evolving horizon charge.
    T=-y*C/(2*s)
    A=-2*y*s*T
    tr=B-y*g.dr(NU,T)
    ingoing={"vv":A,"vr":tr-A/y,"rr":C-2*tr/y+A/y**2}
    p=channel(4,4)["parent"][:350]/np.sqrt(6)
    U=pol.polyval(y,p); Up=pol.polyval(y,pol.polyder(p))
    K=(x*(6+3*x+1.5*x*x)/cap+1j*OMEGA*(1-2*x*x))*U+y*x*x*Up/2
    F=-1j*OMEGA/np.sqrt(4*np.pi)*(T*U+2*r*y/(3*cap)*(r*K-cap*U)*g.dr(NU,T))
    pole=lambda val,k: np.fft.fft(val)[k]/(n*radius**k)
    predicted=pole(F,-1)
    observed=-parameters()[2]
    row=dict(radius=radius,n=n,angular=angular,from_metric_re=predicted.real,from_metric_im=predicted.imag,
             from_source_re=observed.real,from_source_im=observed.imag,abs_diff=abs(predicted-observed))
    for key,v in ingoing.items():
        row["ingoing_"+key+"_max_negative_coefficient"]=max(abs(pole(v,j)) for j in (-1,-2,-3))
    return row


if __name__=="__main__":
    rows=[check(rad,n,ang) for rad,n,ang in [(.1,56,10),(.17,70,12),(.23,80,14)]]
    write_table("horizon_gauge_check.csv",rows)
    for row in rows: print(row)
