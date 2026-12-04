"""Higher order null-infinity expansion for the actual frozen cubic source.

x=1/r=sigma/2. Fits use the zero-spin real mirror-pair prescription and the
regularization c3*r^3+c2*r^2+c1*r+c0 alone. The source's horizon counterterm
must be added separately when evaluating a globally regularized pencil.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from verify_bondi import DATA,endpoint,write
from bondi import LaurentSphere,cubic_asymptotics,rate,KC
import numpy as np
from numpy.polynomial import polynomial as poly


def main():
    specs=[(.025,64,14,20,15),(.020,64,14,20,15),(.024,60,13,21,15),
           (.021,60,14,18,13),(.026,64,14,21,17),(.029,60,15,20,13)]
    coeffs=[]
    for rho,n,na,p,q in specs:
        s=LaurentSphere(rho,n,na,p,q)
        z=cubic_asymptotics(s,True)
        jf=z['shift']*s.f**(-4*rate(KC))
        c={k:s.coeff(jf,k) for k in range(-3,1)}
        src=endpoint(s,z,c)
        coeffs.append(np.array([s.coeff(src,k) for k in range(13)]))
    ref=coeffs[0]
    out=[]
    for k,co in enumerate(ref):
        spread=max(abs(v[k]-co) for v in coeffs)
        out.append(dict(power=k,x_re=co.real,x_im=co.imag,sigma_re=co.real/2**k,
                        sigma_im=co.imag/2**k,max_change_x_coefficient=spread,
                        max_change_term_at_sigma_0p015=spread*.0075**k))
    checks=[]
    for sigma in (.005,.010,.015,.020,.025,.030):
        disk=sigma/2*np.exp(2j*np.pi*np.arange(64)/64)
        t=poly.polyval(disk,ref[:11])
        spread=max(np.max(abs(poly.polyval(disk,v[:11])-t)) for v in coeffs)
        trunc=max(np.max(abs(poly.polyval(disk,v[:13])-poly.polyval(disk,v[:11]))) for v in coeffs)
        checks.append(dict(sigma_radius=sigma,degree=10,largest_circle_change=spread,
                           max_degree_10_to_12_change=trunc,
                           check_real_at_sigma_re=poly.polyval(sigma/2,ref[:11]).real,
                           check_real_at_sigma_im=poly.polyval(sigma/2,ref[:11]).imag))
    write('einstein_scri_source.csv',out);write('einstein_scri_source_stability.csv',checks)
    print(checks)
    assert checks[2]['largest_circle_change']<2e-8
    assert checks[2]['max_degree_10_to_12_change']<1e-10


if __name__=='__main__':
    main()

