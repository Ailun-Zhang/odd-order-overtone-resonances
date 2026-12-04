'Independent radial eigenvalue, angular CF, map and near-extremal checks.'
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
import math
from pathlib import Path
import sys

import numpy as np
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'work'/'scans'))
sys.path.insert(0, str(ROOT/'work'/'matching'))
from kerr_scalar import Solver, angular, cf_root, horizon
from balanced import BalancedSolver


def angular_cf(A, c, m, depth=75):
    """Scalar angular Heun series about cos(theta)=-1, radial basis independent."""
    b = A-m*(m+1)+c*c+2*c*(m+1)
    ratio = 0j
    for j in range(depth,0,-1):
        u = 2*(j+1)*(j+m+1)
        d = b+j*(4*c-j-2*m-1)
        g = -2*c*(j+m)
        ratio = -g/(d+u*ratio)
    return b+2*(m+1)*ratio


def angular_check(m, c):
    A, b = angular(m, c)
    # Seed with a perturbed spectral eigenvalue and solve the independent CF.
    x = optimize.newton(lambda t: angular_cf(t,c,m), A+.003j,
                        x1=A-.003, maxiter=25, tol=5e-14)
    return abs(A-x), abs(b@b-1), abs(angular(m,c,13)[0]-A)


def write(name, rows):
    with (ROOT/'data'/name).open('w',newline='',encoding='utf-8') as stream:
        out = csv.DictWriter(stream,fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def components(row, name, value):
    row[name+'_re'] = value.real
    row[name+'_im'] = value.imag


def validate_spectrum():
    rows = []
    manufactured = []
    for m in [2,3]:
        for a in [0.,.5,.7,.8,.9,.99,.999,.9999]:
            eps = horizon(a)[2]/2
            N = math.ceil((88+8*(m-2))/np.sqrt(eps))
            s = Solver(a,N,m)
            for n,w in enumerate(s.poles):
                fine = cf_root(a,m,n,w,depth=max(1000,math.ceil(65/eps)),
                               angular_size=13)
                nr = s.spectral_contour(n)
                ne = s.spectral_contour(n,radius_fraction=.009)
                ang, unit, ang_ref = angular_check(m,a*w)
                row = dict(chi=a,epsilon=eps,m=m,n=n,N=N)
                for name,val in [('omega_Leaver',w),('omega_spectral',nr)]:
                    components(row,name,val)
                row.update(abs_omega_diff=abs(w-nr),Leaver_refinement=abs(fine-w),
                           spectral_circle_diff=abs(ne-nr),angular_CF_abs_diff=ang,
                           angular_unit_error=unit,angular_truncation_diff=ang_ref)
                rows.append(row)
            # A non-polynomial profile with prescribed analytic derivatives
            # tests every radial coefficient and both characteristic endpoints.
            w=s.poles[0]+.2*eps+.06j*eps
            A = angular(m,a*w)[0]
            from kerr_scalar import radial_coefficients
            b0,b1,b2,c0,c1 = radial_coefficients(a,m,w,A)
            x=s.x
            ex=.31+.1j
            exact=np.exp(ex*x)
            f=(x*(1-x)**2*ex**2+(b0+b1*x+b2*x**2)*ex+c0+c1*x)*exact
            # For user-supplied arrays truncating the DCT at machine noise
            # suppresses roundoff excitation of unresolved high-J adjoints.
            from kerr_scalar import nodal_to_coeff
            from scipy.sparse import linalg as spla
            coeff=nodal_to_coeff(f)
            coeff[abs(coeff)<40*np.finfo(float).eps*np.max(abs(coeff))]=0
            sol=spla.spsolve(s.operator(w,A),s.convert_rhs(coeff))
            from kerr_scalar import coeff_to_nodal
            err=np.max(abs(exact-coeff_to_nodal(sol)))/np.max(abs(exact))
            norm=abs(s.u0[0]-1)
            manufactured.append(dict(chi=a,m=m,N=N,relative_linf=err,abs_scri_u0_minus_1=norm))
    write('solver_qnm_validation.csv',rows)
    write('solver_manufactured.csv',manufactured)
    print('max eigenfrequency |spectral−Leaver|',max(r['abs_omega_diff'] for r in rows))
    print('max angular |matrix−CF|',max(r['angular_CF_abs_diff'] for r in rows))
    print('max manufactured error',max(r['relative_linf'] for r in manufactured))


def cauchy(s, frac=.04):
    w=s.poles[1]
    d=frac*abs(w.imag)*np.exp(2j*np.pi*np.arange(16)/16)
    return np.mean([v*s.z(w+v) for v in d])


def validate_deep():
    from deep_cf import get_poles as wide
    from leading_cycle import MatchedScalar
    rows=[]
    for m in [2,3]:
        mt=MatchedScalar(m)
        for nominal in [.004,.001,.0003,.0001,3e-5,1e-5,3e-6,1e-6]:
            a=1-nominal**2/(1+math.sqrt(1-nominal**2))
            eps=horizon(a)[2]/2
            refs=wide(a,m)
            match=mt.calculate(math.log(2*eps))
            fine = None
            # Change both compactification scale and polynomial degree.
            for fac,hh in [(48+8*(m-2),1.),(64+8*(m-2),.85),(72+8*(m-2),1.2)]:
                N=math.ceil(fac/eps**.25)
                s=BalancedSolver(a,N,m,poles=refs,natural=True,scale_factor=hh)
                r=cauchy(s)
                if fine is not None:
                    change=abs(fine-r)/abs(r)
                else:
                    change=None
                nc=cauchy(s,.032)
                z=s.z(s.omega_c)
                dz=z*(s.omega_c-refs[1])
                rc=match['Kres']
                dc=match['physical_delta_z']
                row=dict(m=m,eps_nominal=nominal,chi=a,epsilon=eps,N=N,H_over_sqrt_2eps=hh)
                for name,val in [('omega0',refs[0]),('omega1',refs[1]),('omega2',refs[2]),
                                 ('R',r),('matched_R',rc),('z_physical',z),('Delta_z',dz),
                                 ('matched_Delta_z',dc)]:
                    components(row,name,val)
                row.update(abs_R=abs(r),abs_matched_R=abs(rc),
                           rel_R_match=abs(r-rc)/abs(rc),rel_Delta_z_match=abs(dz-dc)/abs(dc),
                           rel_R_resolution_change=change,rel_R_circle_change=abs(r-nc)/abs(r),
                           R_correction_over_epsilon_re=(r-rc).real/eps,
                           R_correction_over_epsilon_im=(r-rc).imag/eps,
                           pole_over_gamma=abs(r)/(-refs[1].imag),
                           physical_over_gamma=abs(dz)/(-refs[1].imag))
                if hh==1.2:
                    for n,w in enumerate(refs):
                        got=s.spectral_contour(n, nodes=20)
                        row[f'abs_Leaver_diff_n{n}']=abs(got-w)
                else:
                    for n in range(3):
                        row[f'abs_Leaver_diff_n{n}']=None
                rows.append(row)
                fine=r
            print(m,eps,N,r,'rel matched',row['rel_R_match'],flush=True)
            write('solver_deep_validation.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--deep',action='store_true')
    args=p.parse_args()
    if args.deep:
        validate_deep()
    else:
        validate_spectrum()

