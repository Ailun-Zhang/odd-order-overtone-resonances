"""Generate and verify the cubic endpoint correction, x=1/r, ordinary coefficients."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from pathlib import Path
import csv
import numpy as np
from bondi import LaurentSphere, KC, rate, cubic_asymptotics, quadratic_gauge_test

DATA=Path(__file__).resolve().parents[2]/"data"


def power(n,v):
    return dict(power_of_inverse_r=n,re=float(np.real(v)),im=float(np.imag(v)))


def endpoint(space,z,coeff,k=None):
    # Original Regge-Wheeler-gauge waveform is exp(i Omega r*) times raw;
    # the compactified waveform is multiplied by exp[i Omega (r*−h)].
    f=space.f; x=space.x
    if k is None:
        k=rate(KC)
    phase=f**(-4*k)
    c=sum(v*x**j for j,v in coeff.items())
    v=2*f*x*x*(12+12*x+18*x*x+9*x**3)/(2+3*x)**2
    ret=c/phase
    d=f*space.dr(ret)
    lc=f*space.dr(d)-2*k*d-v*ret
    reg=(z['raw']+lc)*phase/(x*x*f)
    return reg


def write(name,rows):
    with (DATA/name).open("w",encoding="utf-8",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)


def main():
    specs=[(.026,40,13),(.025,40,14),(.023,44,14),(.025,44,15),(.022,44,16)]
    checks=[]; coeffs_list=[]; contacts=[]; ends=[]
    for rho,n,na in specs:
        s=LaurentSphere(rho,n,na)
        z=cubic_asymptotics(s,True)
        q44=quadratic_gauge_test(s)[0]
        jf=z['shift']*s.f**(-4*rate(KC))
        co={k:s.coeff(jf,k) for k in range(-3,1)}
        coeffs_list.append(co); contacts.append(z['contact'])
        reg=endpoint(s,z,co); ends.append([s.coeff(reg,k) for k in range(3)])
        # Opposite-direction identity: source in independent lower-order Bondi
        # metric versus raw source plus d'Alembertian of the cubic Lie shift.
        near=max(abs(s.coeff(z['difference'],j)) for j in range(-4,3))
        graded=[dict(test='quadratic_44_complex_strain',error=abs(q44-(.15312262696329737-.010443911001887731j)),tol=2e-10),
                dict(test='cubic_Lie_source_identity_to_x2', error=near,tol=2e-7),
                dict(test='Bondi_source_starts_at_x2', error=max(abs(s.coeff(z['bondi'],j)) for j in range(-4,2)),tol=2e-8),
                dict(test='compact_regular_source_has_no_poles',error=max(abs(s.coeff(reg,j)) for j in range(-5,0)),tol=2e-8)]
        with (DATA/'quadratic_convergence.csv').open() as fh:
            rows=list(csv.DictReader(fh))
        for (ell,m),amp in z['quadratic_shears'].items():
            row=max((v for v in rows if int(v['l'])==ell and int(v['m'])==m),key=lambda v:int(v['N']))
            ref=complex(float(row['ratio_re']),float(row['ratio_im']))
            graded.append(dict(test=f'Bondi_shear_vs_TT_{ell}{m}',error=abs(amp-ref),tol=2e-7))
        for a in graded:
            checks.append(dict(rho=rho,radial_points=n,angular_points=na,**a,
                               passed=bool(a['error']<a['tol'])))
    final=coeffs_list[1]; crows=[]
    for k,v in final.items():
        spread=max(abs(co[k]-v) for co in coeffs_list)
        crows.append(dict(term='ADD_to_factored_master',**power(k,v),max_change=spread))
    crows.append(dict(term='ADD_to_Bondi_master_before_sqrt6',**power(0,contacts[1]),
                      max_change=max(abs(x-contacts[1]) for x in contacts)))
    # x=1/r. The coefficients multiply x^0, x^1,... in the unit convention of
    # the resolvent worker. A horizon counterterm added by its driver is separate.
    for k in range(3):
        crows.append(dict(term='regular_source_series_with_only_scri_counterterm',
                          **power(k,ends[1][k]),max_change=max(abs(v[k]-ends[1][k]) for v in ends)))
    write('einstein_bondi_counterterm.csv',crows)
    write('einstein_bondi_validation.csv',checks)
    assert all(v['passed'] for v in checks),[v for v in checks if not v['passed']]
    for row in crows:print(row)
    print('maximum source transformation error through x^2', max(v['error'] for v in checks if 'Lie_source' in v['test']))


if __name__=='__main__':
    main()

