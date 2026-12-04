"""Validate and scan the actual cubic source with independent horizon-Taylor moments."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from functools import lru_cache
import numpy as np
from scipy.special import beta
from numpy.polynomial import polynomial as P
from numpy.polynomial import chebyshev as C
from cubic_moments import DATA, DRIVE, parameters, moments, adjoint_at_scri, local_moments
from solve_quadratic import radial_coefficients


def read_disk(pattern):
    file=next(DATA.glob(f"quadratic_cubic_disk_{pattern}_*.npz"))
    with np.load(file) as d:
        k=np.arange(len(d['weighted']))
        return d['weighted']/d['radius']**k


def compose(disks):
    """Use low-index moments from inner circles and late moments from outer circles."""
    prev=0;out=[]
    for radius,cut in disks:
        co=read_disk(radius)
        if cut<=prev or cut>len(co):
            raise ValueError("inconsistent source coefficient splice")
        out.extend(co[prev:cut]);prev=cut
    return np.array(out)


def read_real(degree=112):
    with np.load(next(DATA.glob(f"quadratic_cubic_real_{degree}_*.npz"))) as g:
        return g['y'],g['weights'],g['values']


@lru_cache(None)
def basis(w,n):
    return moments(w,n)


def eval_out(w,src,grid, *, order=5,loc=4,depth=1250):
    y,weights,f=grid;k=np.arange(len(src))
    q=adjoint_at_scri(w,order,loc)
    # The source is held fixed, including every factor of DRIVE inside it.
    near=np.dot(weights*y**loc*P.polyval(1-y,q),f)
    rest=basis(w,depth)[:len(src)]-sum(q[j]*beta(k+loc+1,j+1) for j in range(len(q)))
    return np.sqrt(6)*(np.dot(rest,src)+near+parameters()[1])


def xy(key,w):
    return {key+'_re':float(np.real(w)), key+'_im':float(np.imag(w))}


def csv_out(file,rows):
    with (DATA/file).open("w",newline="",encoding="utf-8") as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)


def residues(src,radius=.00032,depth=1250):
    """Richardson symmetric on a non-real radial direction; the contact has zero residue."""
    out=[]
    for w in POLES:
        q=radius*(.8+.6j)
        def sym(z):
            diff=(basis(w+z,depth)-basis(w-z,depth))[:len(src)]
            return np.dot(diff,src)*z/2
        out.append(np.sqrt(6)*(4*sym(q/2)-sym(q))/3)
    return np.array(out)


POLES=np.array([.3736716844180418-.0889623156889357j,
                .34671099687916346-.2739148752912348j,
                .3010534546123664-.4782769832230718j])


def validate_samples(src,grid):
    """Control the forcing normalization, Nollert linear solve, and adjoint subtraction."""
    y,wt,_=grid
    a,b,c,den=radial_coefficients(2,DRIVE)
    # L = 2 times our compact pencil in solve_quadratic.py, and U=y^j.
    out=[]
    from scipy.signal import lfilter
    for j in (0,1,3,8):
        u=P.polypow([0.,1.],j)
        num=2*P.polyadd(P.polyadd(P.polymul(a,P.polyder(u,2)),P.polymul(b,P.polyder(u))),P.polymul(c,u))
        f=P.polyval(y,num)/P.polyval(y,den)
        rr=np.zeros(225);rr[0]=1
        co=lfilter(num,den,rr)
        amp=eval_out(DRIVE,co,(y,wt,f))/np.sqrt(6)-parameters()[1]
        out.append(dict(check='L_drive(y^j) returns y^j(1)',value=j,absolute_error=abs(amp-1)))
    return out


def main():
    src=compose([(.61,13),(.8,27),(.93,92),(.965,156),(.969,310)])
    grid=read_real()
    srccases=[
      ('single_0.905_to_110',read_disk(.905)[:110]),
      ('single_0.945_to_156',read_disk(.945)[:156]),
      ('single_0.965_to_260',read_disk(.965)[:260]),
      ('composite_to_120',src[:120]),('composite_to_175',src[:175]),
      ('composite_to_240',src[:240]),('composite_to_310',src)]
    if any(DATA.glob("quadratic_cubic_disk_0.981_*.npz")):
        far=compose([(.61,13),(.8,27),(.93,92),(.965,156),(.969,250),(.981,410)])
        srccases.append(('composite_to_410',far))
        # Both outer radii provide independent high-order coefficients throughout this range.
        src=far
    summary=[]; dat=[]
    for label,co in srccases:
        z=eval_out(DRIVE,co,grid);res=residues(co)
        summary.append(dict(source_case=label,source_terms=len(co),real_quadrature=112,
                 subtraction_order=5,subtraction_loc=4,radial_depth=1250,
                 **xy('z',z),**xy('R0',res[0]),**xy('R1',res[1]),**xy('R2',res[2])))
    for dep,qr,order,loc in ((800,112,5,4),(1850,112,5,4),(1250,80,5,4),(1250,144,5,4),(1250,160,5,4),(1250,112,3,0),(1250,112,7,7)):
        z=eval_out(DRIVE,src,read_real(qr),depth=dep,order=order,loc=loc)
        rr=residues(src,depth=dep)
        summary.append(dict(source_case='numerical_control',source_terms=len(src),real_quadrature=qr,
                   subtraction_order=order,subtraction_loc=loc,radial_depth=dep,
                   **xy('z',z),**xy('R0',rr[0]),**xy('R1',rr[1]),**xy('R2',rr[2])))
    controls=validate_samples(src,grid)
    csv_out("quadratic_cubic_functional_controls.csv",controls)
    csv_out("quadratic_cubic_functional_convergence.csv",summary)
    final=eval_out(DRIVE,src,grid);rr=residues(src)
    comparison=[]
    for n,pole in enumerate(POLES):
        partial=rr[n]/(DRIVE-pole)
        b=final-partial
        comparison.append(dict(n=n,**xy('omega_n',pole),**xy('R',rr[n]),**xy('P_at_drive',partial),
                           **xy('regular_direct_at_drive',b),**xy('z',final),
                           **xy('K',-1j*(DRIVE-POLES[1])*final),
                           abs_pole_ratio_to_n1=abs(partial)/abs(rr[1]/(DRIVE-POLES[1])),
                           amplitude_fraction=abs(partial)/(abs(partial)+abs(b))))
    csv_out('quadratic_cubic_independent_selectivity.csv',comparison)
    fits=[]
    direction=(DRIVE-POLES[1])/abs(DRIVE-POLES[1])
    nodes=np.r_[-np.array([1.,.8,.62,.46,.34,.24,.16,.095,.045,.018]),
                 [.018,.045,.095,.16,.24,.34,.46,.62,.8,1.]]
    for i,p in enumerate(POLES):
        spacing=min(abs(p-q) for j,q in enumerate(POLES) if i!=j)
        qs=.14*spacing*np.exp(2j*np.pi*(np.arange(28)+.3)/28)
        circle=np.mean([z*eval_out(p+z,src,grid) for z in qs])
        for half in (.16,.20,.24):
            ray=direction*half*spacing;qs=ray*nodes
            zs=np.array([eval_out(p+q,src,grid) for q in qs])
            for deg in (3,5,7):
                design=np.column_stack((np.ones(len(qs)),nodes[:,None]*C.chebvander(nodes,deg)))
                coef=np.linalg.lstsq(design,qs*zs,rcond=None)[0]
                reg=lambda z:C.chebval(z/ray,coef[1:])/ray
                r=coef[0];delta=DRIVE-p;pole=r/delta;direct_reg=final-pole
                fits.append(dict(overtone=i,regular_degree=deg,line_window_over_spacing=half,
                            **xy('R_fit',r),**xy('R_circle',circle),**xy('R_Richardson',rr[i]),
                            fit_vs_circle=abs(r-circle),fit_vs_richardson=abs(r-rr[i]),
                            **xy('pole_at_drive',pole),**xy('background_direct',direct_reg),
                            fit_at_drive_abs_error=abs(reg(delta)-direct_reg) if i==1 else '',
                            **xy('z_drive',final),pole_fraction=abs(pole)/(abs(pole)+abs(direct_reg))))
                if deg==7 and half==.24:
                    for q,z in zip(qs,zs):
                        dat.append(dict(overtone=i,sample='line',**xy('Omega',p+q),**xy('detuning',q),
                                     **xy('z',z),**xy('pole_piece',r/q),**xy('fitted_regular',reg(q)),
                                     **xy('z_fit',r/q+reg(q))))
                    if i==1:
                        dat.append(dict(overtone=i,sample='withheld_drive',**xy('Omega',DRIVE),**xy('detuning',delta),
                                     **xy('z',final),**xy('pole_piece',pole),**xy('fitted_regular',reg(delta)),
                                     **xy('z_fit',pole+reg(delta))))
    csv_out('quadratic_cubic_independent_scan.csv',dat)
    csv_out('quadratic_cubic_independent_fits.csv',fits)
    print("controls",max(x['absolute_error'] for x in controls))
    print("z,R",final,rr)
    for i in (0,1,2):
        x=[v for v in fits if v['overtone']==i][-1]
        print("pole",i,"line/circle delta",x['fit_vs_circle'],"fraction",x['pole_fraction'])


if __name__=="__main__":
    main()
