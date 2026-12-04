"""The linear Komar charge of the driven neutral metric on exact Kerr spheres.

For an axisymmetric metric ∂_a(sqrt(-g) (d phi)^ax)=-2 sqrt(-g) R^x_phi.
Use the time and radial equations independently. The field being measured here
is H0 in the IRG-parent source convention. Quadratic cut terms are separate.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import integrate, special

HERE = Path(__file__).resolve().parent
TRACKS = HERE.parents[1]
PROJECTION_DIR = (_RELEASE_ROOT / 'near_horizon/projection')/"work"
sys.path.insert(0,str(PROJECTION_DIR))
from gravity_tangent import Grid, P, ETA, BETA, reflect, conj, times, add, leading
from fields import Jet, coordinates, data, kerr
from curvature import einstein
from matching_log import smooth
import kerr_parent_flux as hertz


def radial(e, omega, hs, lam, center, stretch, offset):
    # Integrate z^(5/2) times the regular Hertz factor in log z. The original
    # unscaled ODE loses relative accuracy at fixed exterior r and small eps.
    alpha = 2.5
    b0,b1,b2 = 6-2*hs, 6-4j*omega*(1+e), -2j*omega*e
    c0,c1 = 4-lam-10j*omega*(1+e), -10j*omega*e
    coeff = [1.+0j]
    for j in range(26):
        prev = coeff[j-1] if j else 0.
        coeff.append(-((j*(j-1+b1)+c0)*coeff[j]+((j-1)*b2+c1)*prev)/((j+1)*(2*j+b0)))
    val = np.polynomial.polynomial.polyval
    y = val(offset, coeff)
    dy = val(offset, np.polynomial.polynomial.polyder(coeff))
    def f(t, pair):
        z = np.exp(t)
        B = (b0+z*(b1+z*b2))/(z+2)
        C = z*(c0+z*c1)/(z+2)
        a,da = pair
        return da,(2*alpha+1-B)*da+(-alpha*(alpha+1)+alpha*B-C)*a
    z = center-1
    sol = integrate.solve_ivp(f,(np.log(offset),np.log(z)),
        offset**alpha*np.array([y,alpha*y+offset*dy]),method="DOP853",rtol=1.2e-13,atol=1.8e-16)
    assert sol.success
    F,dF = sol.y[:,-1]
    a=[F*z**(-alpha),(dF-alpha*F)*z**(-alpha-1)]
    B,Bp,C=b0+z*(b1+z*b2),b1+2*b2*z,c0+c1*z
    for j in range(3):
        prev = a[j-1] if j else 0.
        a.append(-((j+1)*(2*center*j+B)*a[j+1]+(j*(j-1+Bp)+C)*a[j]+
                   ((j-1)*b2+c1)*prev)/((center**2-1)*(j+2)*(j+1)))
    return Jet({(j,0):v*stretch**j for j,v in enumerate(a)})


def surface_charges(bg, H, wt, mu):
    """Linear axial Komar J and minus the Hamiltonian of d/dtau (IW form)."""
    g,dg,_ = bg
    h,dh,_ = H
    gi = np.linalg.inv(g)
    dgi = -gi@h@gi
    measure = np.sqrt(-np.linalg.det(g))/np.sqrt(1-mu**2)
    trace = np.trace(gi@h,axis1=1,axis2=2)/2
    def komar(index):
        def exterior(der):
            A = der[:,:,:,index]
            return A-A.swapaxes(1,2)
        F,dF = exterior(dg),exterior(dh)
        return (dgi@F@gi+gi@F@dgi+gi@dF@gi)[:,0,1]+trace*(gi@F@gi)[:,0,1]
    def lower(d):
        return (d.swapaxes(1,2)+d.transpose(0,2,3,1)-d)/2
    conn = np.einsum("nrm,nmij->nrij",gi,lower(dg))
    dconn = np.einsum("nrm,nmij->nrij",gi,lower(dh)-np.einsum("nab,nbij->naij",h,conn))
    theta_x = np.einsum("nij,nij->n",gi,dconn[:,1])-np.einsum("nj,naja->n",gi[:,1],dconn)
    return np.array([wt@(measure*komar(3)),wt@(measure*(komar(0)-theta_x))]).real/8


def constraint(bg,source,wt,mu,q,index=3):
    g = bg[0]
    measure = np.sqrt(-np.linalg.det(g))/np.sqrt(1-mu**2)
    mixed = (np.linalg.inv(g)@source)[:,:,index]
    return np.array([(wt@(measure*mixed[:,1])/q).real,(wt@(measure*mixed[:,0])).real])/4


@lru_cache(None)
def fields(e,x,hs,w,nodes,offset):
    mu,wt = special.roots_legendre(nodes)
    xyz = coordinates(x,mu)
    bg = data(kerr(*xyz,e,ETA),0,0,nodes)
    a = hertz.finite_parent(*xyz,e,ETA,hs,w,nodes,offset)
    h = add(a,times(BETA,reflect(a)))
    q = 2*hs.real/(1+e*ETA)
    src = -einstein(bg,h,conj(h))[3]
    J, dJ = constraint(bg,src,wt,mu,q)
    scale = data(kerr(*xyz,e,ETA),-q,0,nodes)
    model = constraint(bg,einstein(bg,scale)[1],wt,mu,q)[0]
    measured,qt_model = surface_charges(bg,scale,wt,mu)
    qt, dqt = constraint(bg,src,wt,mu,q,0)
    qt_model_source = constraint(bg,einstein(bg,scale)[1],wt,mu,q,0)[0]
    return J,dJ,model,measured,qt,dqt,qt_model,qt_model_source


def main():
    with ((_RELEASE_ROOT / 'near_horizon/flux')/"data"/"spectrum.csv").open() as f:
        outgoing = {float(row["epsilon"]):complex(float(row["w0_re"]),float(row["w0_im"]))
                    for row in csv.DictReader(f)}
    with np.load(PROJECTION_DIR/"gravity_primary_metrics.npz") as f:
        prim = dict(f)
    with (HERE/"axial_throat.csv").open("w",newline="") as f:
        out = csv.writer(f)
        out.writerow("x from_source from_metric absolute_error Qt_source Qt_metric Qt_error".split())
        for x in (2.,8.,64.,1024.):
            grid=Grid(x,42)
            h0=leading(grid,prim)[1]
            js=constraint(grid.bg,grid.source2()[1],grid.wt,grid.mu,1.)[0]
            jm,qm=surface_charges(grid.bg,h0,grid.wt,grid.mu)
            qs=constraint(grid.bg,grid.source2()[1],grid.wt,grid.mu,1.,0)[0]
            out.writerow((x,js,jm,abs(js-jm),qs,qm,abs(qm-qs)))
            print("leading",x,js,jm,flush=True)
    original_radial = hertz.radial
    hertz.radial = radial
    try:
        with (HERE/"axial_exterior.csv").open("w",newline="") as f:
            out=csv.writer(f)
            out.writerow(("branch eps x r J_from_S dJ_dx unit_scale_J_source unit_scale_J_Komar grid_error "
                          "minus_Htau dQt_dx M_from_S two_M_minus_J_over_eps unit_scale_Qt_metric unit_scale_Qt_source").split())
            for e in (.01,.001,.0001):
                a,kap=np.sqrt(1-e*e),e/(2*(1+e))
                ss,_=smooth(e,0,22,12,-P.imag,ETA)
                tags = (("smooth",ss,a/(1+e)-1j*kap*ss),
                        ("outgoing",1j*(outgoing[e]-a/(1+e))/kap,outgoing[e]))
                for tag,hs,w in tags:
                    for x in (2.,8.,e**(-.5),.2/(e*(1+e*ETA)),1/(e*(1+e*ETA)),3/(e*(1+e*ETA))):
                        j,dj,t,m,qt,dqt,qm,qs=fields(e,x,hs,w,42,.045)
                        j2=fields(e,x,hs,w,32,.067)[0]
                        omega_prime=a/(2*(1+e))-e*ETA*kap
                        M=omega_prime*j-kap*(1+e*ETA)*qt
                        out.writerow((tag,e,x,1+e*(1+e*ETA)*x,j,dj,t,m,abs(j-j2),
                                      qt,dqt,M,(2*M-j)/e,qm,qs))
                        if tag=="smooth":
                            print(tag,e,"r",1+e*(1+e*ETA)*x,"J",j,"scale",t,m,flush=True)
        with (HERE/"axial_annuli.csv").open("w",newline="") as f:
            out=csv.writer(f)
            out.writerow("eps rlow rhigh nodes J_outer_minus_inner radial_constraint error Qt_jump Qt_integral Qt_error".split())
            for e in (.01,.001):
                hs,_=smooth(e,0,22,12,-P.imag,ETA)
                w=np.sqrt(1-e*e)/(1+e)-1j*(e/(2*(1+e)))*hs
                for r1,r2 in ((1.2,1.5),(1.5,2.)):
                    xl,xr=(np.array([r1,r2])-1)/(e*(1+e*ETA))
                    def boundaries(index):
                        return fields(e,xr,hs,w,42,.045)[index]-fields(e,xl,hs,w,42,.045)[index]
                    jump,jump_q=boundaries(0),boundaries(4)
                    for n in (6,10):
                        t,wt=special.roots_legendre(n)
                        state=np.array([fields(e,xl+(xr-xl)*(1+u)/2,hs,w,42,.045) for u in t])
                        integral,iq=(xr-xl)/2*(wt@state[:,[1,5]])
                        out.writerow((e,r1,r2,n,jump,integral,abs(integral-jump),jump_q,iq,abs(jump_q-iq)))
                        print("annulus",e,r1,r2,n,jump,integral,flush=True)
    finally:
        hertz.radial=original_radial


if __name__=="__main__":
    main()
