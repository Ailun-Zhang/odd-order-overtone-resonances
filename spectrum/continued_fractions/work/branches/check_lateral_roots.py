"""Solve the full complex equation when the displacement is resolved in double precision."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import numpy as np
from angular_check import ROOT
from near_radial import solve_x


if __name__=='__main__':
    source=np.genfromtxt(ROOT/'data/axis_lateral.csv',delimiter=',',names=True)
    with (ROOT/'data/axis_lateral_checks.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['l','k','chi','eps','right_lip_Re_omega_linear',
                      'right_lip_Re_omega_complex_solve','right_lip_Im_omega_complex_solve',
                      'abs_residual','N'])
        for r in source:
            l,k,a,ep=int(r['l']),int(r['k']),r['chi'],r['eps']
            wr=r['right_lip_Re_omega_est_2N']
            if abs(wr)<1e-10: continue
            x=wr/ep-1j*r['minus_Im_omega_over_eps']
            dep=int(r['N2'])
            x,A,err=solve_x(l,0,k,a,ep,x,dep,inversion=l-2+k)
            if err>2e-8 or ep*x.real>=0: raise ArithmeticError((l,k,a,x,wr,err))
            out.writerow([l,k,a,ep,wr,ep*x.real,ep*x.imag,err,dep])
