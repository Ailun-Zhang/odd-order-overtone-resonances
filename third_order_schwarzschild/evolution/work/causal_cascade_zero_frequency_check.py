"""Whole-waveform check on the negative-imaginary axis with published q20 source.

The harmonics 22 x 20 -> 22 and 22 x (2,-2) -> 20 have equal Wigner factors
for L_out=L1=L2=2. Give the axisymmetric free second parent the mirror
frequency and radial mode. Then the cross daughter is at nu=-2i gamma and
its independently evolved full waveform (background, tails and drive) must
reproduce H_20^(2)/sqrt(6). No separation of its on-cut exponential is needed.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
from numpy.polynomial import polynomial as pol
from sympy.physics.wigner import wigner_3j
from threadpoolctl import threadpool_limits

from causal_cascade_run import exchange,solve_forcing
from evolution_td import RWZGrid,W220,parent_coefficients
from quadratic_td_shoot import write_csv
from quadratic_td_sources import DATA,driving_frequency,rhs_and_observable


def main():
    angular=wigner_3j(2,2,2,2,0,-2)/wigner_3j(2,2,2,2,-2,0)
    assert angular==1
    rows=[]
    t=np.arange(801)*.1
    for N in (64,80):
        g=RWZGrid(N,2)
        u=pol.polyval(1-g.sigma,parent_coefficients().conj())
        w2=-W220.conjugate()
        R,h,U=exchange(g,2,0,u,t,.012,6,(w2,u))
        truth,b0,b1=rhs_and_observable(2,0,g.sigma)
        s=-1j*driving_frequency(0)
        expected_R=np.exp(s*t[:,None])*truth/(6*np.sqrt(6))
        fixed_contact=b0*np.exp(s*t)/np.sqrt(6)
        wave=np.sqrt(6)*solve_forcing(g,t,R)+h
        ref=(b0*np.exp(s*t)+b1*g.evolve(t,drive=(truth,s)))/np.sqrt(6)
        rows.append(dict(N=N,dt=.1,max_raw_source_peak=np.max(abs(expected_R)),
                         max_abs_source_difference=np.max(abs(R-expected_R)),
                         max_Bondi_contact_difference=np.max(abs(h-fixed_contact)),
                         max_on_cut_waveform=np.max(abs(ref)),
                         max_abs_on_cut_waveform_difference=np.max(abs(wave-ref)),
                         max_free_parent_error=np.max(abs(U-u*np.exp(-1j*w2*t[:,None])))))
    print(rows)
    write_csv(DATA/"causal_cascade_on_cut_waveform_check.csv",rows)


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
