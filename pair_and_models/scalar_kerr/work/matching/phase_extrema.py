"""Numerically locate cycle extrema and check the size of omitted Fourier harmonics."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import numpy as np
from scipy.optimize import minimize_scalar
from leading_cycle import DATA, MatchedScalar


def diagnostics(m):
    cal=MatchedScalar(m)
    def at(phase):
        return cal.calculate(-phase/(2*cal.delta))
    def values(result):
        r=result['Kres']
        c=result['physical_delta_z']
        gam=-result['nu1'].imag/2
        return {'Kres_abs':abs(r),'delta_z_abs':abs(c),'frozen_derivative_abs':abs(result['derivative_frozen_Kres']),
                'epsilon_R_over_gamma':abs(r)/gam,'epsilon_delta_z_over_gamma':abs(c)/gam,
                'pole_fraction':abs(r)/(abs(r)+abs(c-r)),
                'abs_relative_regular':abs(c-r)/abs(c),'detuning_over_gamma':abs(result['delta_nu'])/(2*gam)}
    count=2048
    step=2*np.pi/count
    param=np.arange(count)*step
    samples=[at(p) for p in param]
    metrics=[values(r) for r in samples]
    rows=[]
    for name in metrics[0]:
        y=np.asarray([r[name] for r in metrics])
        row={'ell_m':m,'quantity':name,'phase_grid':count}
        for k,sgn,method in [('min',1,np.argmin),('max',-1,np.argmax)]:
            mid=param[method(y)]
            v=minimize_scalar(lambda s:sgn*values(at(s))[name],method='bounded',bounds=(mid-step,mid+step),
                              options={'xatol':1e-11})
            row[k]=sgn*v.fun
            row['phase_at_'+k]=v.x%(2*np.pi)
        rows.append(row)
    k=np.fft.fftfreq(count,d=1/count).astype(int)
    for key in ['Kres','physical_delta_z','derivative_frozen_Kres']:
        coeff=np.fft.fft(np.array([r[key] for r in samples]))/count
        print(m,key,'first harmonics',abs(coeff[1]),abs(coeff[-1]),
              'sum of all other discrete harmonics',np.sum(abs(coeff[abs(k)!=1])),
              'max absolute discrete high harmonic |k|>20',np.max(abs(coeff[abs(k)>20])))
    return rows


if __name__=='__main__':
    rows=diagnostics(2)+diagnostics(3)
    with (DATA/'matched_phase_extrema.csv').open('w',encoding='utf-8',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

