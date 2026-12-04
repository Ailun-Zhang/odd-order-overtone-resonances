"""Near-extremal asymptote of (3,1,k0)+(3,1,k2) -> (6,2,k3)."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv,math
import numpy as np
from angular_check import ROOT,delta_value
from near_radial import seed,solve_x


if __name__=='__main__':
    beta31=delta_value(3,1)[1].imag
    beta62=delta_value(6,2)[1].imag
    lead=.5j*(.5+beta62-2*beta31)
    rows=[]
    for ep in np.geomspace(1e-6,.03,32):
        a=math.sqrt((1-ep)*(1+ep))
        vals=[]
        shifts=[]
        for l,m,k in [(3,1,0),(3,1,2),(6,2,3)]:
            x,A,err=solve_x(l,m,k,a,ep,seed(l,m,k),1800)
            xd,Ad,ed=solve_x(l,m,k,a,ep,x,5000,inversion=k+2)
            shifts.append(abs(xd-x))
            vals.append(xd)
        d=ep*(vals[0]+vals[1]-vals[2])
        b=(d/ep-lead)/ep
        rows.append([ep,a,d.real,d.imag,abs(d)/(ep*abs(vals[2].imag)),
                     lead.imag,b.real,b.imag,max(shifts)])
    cols='eps,chi,detuning_re,detuning_im,q,analytic_linear_coeff_im,quadratic_coeff_estimate_re,quadratic_coeff_estimate_im,max_abs_depth_shift_x'
    np.savetxt(ROOT/'data/deep_best_quadratic.csv',np.array(rows),fmt='%.17g',delimiter=',',header=cols,comments='')
    ar=np.array(rows)
    for n in [6,12,24,32]:
        p,logC=np.polyfit(np.log(ar[:n,0]),np.log(abs(ar[:n,2]+1j*ar[:n,3])),1)
        print(n,ar[n-1,0],p,np.exp(logC), ar[0,6:8])
