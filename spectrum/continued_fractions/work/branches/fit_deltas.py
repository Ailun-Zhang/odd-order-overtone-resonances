"""Fit the scaled, complex frequency intercept independently for each ZDM label."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import numpy as np
from angular_check import ROOT, delta_value


if __name__=='__main__':
    T=np.genfromtxt(ROOT/'data/branch_tracks.csv',delimiter=',',names=True)
    with (ROOT/'data/zdm_delta_fits.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['l','m','k','points','order_in_scaled_frequency','eps_min','eps_max',
                      'delta_analytic_re','delta_analytic_im','delta_fit_re','delta_fit_im',
                      'c2_eff_re','c2_eff_im','max_abs_fit_error_scaled'])
        for l,m,k in sorted({(int(r['l']),int(r['m']),int(r['k'])) for r in T}):
            rows=T[(T['l']==l)&(T['m']==m)&(T['k']==k)]
            rows=np.sort(rows,order='eps')
            _,delta=delta_value(l,m)
            for count in (6,10,14):
                q=rows[:count]
                eps=q['eps']
                z=-2*((q['Re']-.5*m)+1j*q['Im'])/eps-1j*(k+.5)
                for degree in (1,2):
                    coeff=np.polynomial.polynomial.polyfit(eps,z,degree)
                    fit=np.polynomial.polynomial.polyval(eps,coeff)
                    c2=-coeff[1]/2
                    out.writerow([l,m,k,count,degree,min(eps),max(eps),
                                  delta.real,delta.imag,coeff[0].real,coeff[0].imag,
                                  c2.real,c2.imag,max(abs(fit-z))])
