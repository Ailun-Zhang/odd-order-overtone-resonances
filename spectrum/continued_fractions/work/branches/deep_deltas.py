"""Tighter spin windows for the five angular weights, all k=0..3."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv, math
import numpy as np
from angular_check import delta_value, ROOT
from near_radial import solve_x, seed


if __name__=='__main__':
    with (ROOT/'data/zdm_deep_delta_samples.csv').open('w',newline='') as fs, \
         (ROOT/'data/zdm_deep_delta_fits.csv').open('w',newline='') as ff:
        out=csv.writer(fs)
        fits=csv.writer(ff)
        out.writerow(['l','m','k','chi','eps','x_re','x_im','A_re','A_im','N',
                      'abs_depth_shift_x','abs_radial_residual'])
        fits.writerow(['l','m','k','eps_min','eps_max','points','order_scaled','delta_analytic_re',
                       'delta_analytic_im','delta_fit_re','delta_fit_im','c2_eff_re','c2_eff_im',
                       'max_abs_scaled_fit_error','max_abs_depth_shift_x'])
        for l,m in [(2,2),(3,3),(4,4),(3,2),(4,2)]:
            _,d=delta_value(l,m)
            epsv=np.geomspace(.00025,.002,11) if d.real else np.geomspace(.000025,.002,16)
            for k in range(4):
                z=[]
                shifts=[]
                for ep in epsv:
                    a=math.sqrt((1-ep)*(1+ep))
                    x0=seed(l,m,k)
                    dep=int(16/(ep*m/2)) if d.real else 2100
                    x,A,e=solve_x(l,m,k,a,ep,x0,dep)
                    xd,Ad,ed=solve_x(l,m,k,a,ep,x,2*dep,inversion=k+1)
                    shift=abs(x-xd)
                    if shift>1.e-6 or abs(xd-x0)>.12 or ed>1e-7:
                        raise ArithmeticError((l,m,k,ep,xd,x0,shift,ed))
                    # w-m/2 = eps*x - m eps^2/[2(1+a)], no frequency subtraction.
                    deff=-2*(xd-m*ep/(2*(1+a)))-1j*(k+.5)
                    z.append(deff)
                    shifts.append(shift)
                    out.writerow([l,m,k,a,ep,xd.real,xd.imag,Ad.real,Ad.imag,2*dep,shift,ed])
                for lim in (6,len(epsv)):
                    for degree in (1,2):
                        coeff=np.polynomial.polynomial.polyfit(epsv[:lim],z[:lim],degree)
                        c2=-coeff[1]/2
                        dens=np.polynomial.polynomial.polyval(epsv[:lim],coeff)
                        fits.writerow([l,m,k,epsv[0],epsv[lim-1],lim,degree,d.real,d.imag,
                                       coeff[0].real,coeff[0].imag,c2.real,c2.imag,
                                       max(abs(dens-z[:lim])),max(shifts[:lim])])
                fs.flush()
                ff.flush()
                print('deep delta',l,m,k,max(shifts),flush=True)
