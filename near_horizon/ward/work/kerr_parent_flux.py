"""Exact finite-spin one-helicity ingoing field and its raw quadratic flux.
Use either an exact QNM (outgoing at infinity) or a local ingoing solution
whose primed frequency is held fixed. Only the former is a Kerr QNM. No
perturbative parent-field or Ward identity is used to compute either flux.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
from pathlib import Path
import csv
import numpy as np
from scipy import integrate, linalg, special
from fields import Jet,coordinates,harmonic,matrix,data,kerr
from curvature import einstein,contractions
from spectrum import angular_matrices,constants,pole

HERE=Path(__file__).resolve().parent


def radial(e,omega,sraw,lam,center,stretch,offset):
    # Spin -2, advanced (v,phi_tilde) dependence stripped. Write R=(y^2-1)^2 Y,
    # y=(r-1)/eps. In these variables the horizon-ingoing Y is analytic.
    b0=6-2*sraw
    b1=6-4j*omega*(1+e)
    b2=-2j*omega*e
    c0=4-lam-10j*omega*(1+e)
    c1=-10j*omega*e
    series=[1]
    for j in range(18):
        prev=series[j-1] if j else 0
        series.append(-((j*(j-1+b1)+c0)*series[j]+((j-1)*b2+c1)*prev)/
                      ((j+1)*(2*j+b0)))
    y0=np.polynomial.polynomial.polyval(offset,series)
    dy0=np.polynomial.polynomial.polyval(offset,np.polynomial.polynomial.polyder(series))
    def rhs(y, pair):
        z=y-1
        return pair[1],-((b0+z*(b1+z*b2))*pair[1]+(c0+z*c1)*pair[0])/(z*(2+z))
    sol=integrate.solve_ivp(rhs,(1+offset,center),[y0,dy0],method="DOP853",rtol=7e-14,atol=8e-16)
    assert sol.success
    a=list(sol.y[:,-1])
    z=center-1
    B, Bp=b0+z*(b1+z*b2),b1+2*b2*z
    C=c0+c1*z
    for j in range(3):
        prev=a[j-1] if j else 0
        a.append(-((j+1)*(2*center*j+B)*a[j+1]+(j*(j-1+Bp)+C)*a[j]+
                    ((j-1)*b2+c1)*prev)/((center**2-1)*(j+2)*(j+1)))
    return Jet({(j,0):value*stretch**j for j,value in enumerate(a)})


def finite_parent(x,u,st,e,eta,sraw,w,count,offset):
    a=np.sqrt(1-e**2)
    d=1+e*eta
    y=d*x
    r=1+e*y
    sigma=r*r+(a*u)**2
    freq=(sraw+2j*e*eta)/d
    free,cos,cos2=angular_matrices(22)
    aw=a*w
    vals,vec=linalg.eig(free-4*aw*cos-aw**2*cos2)
    idx=np.argmin(np.abs(vals-0.54))
    v=vec[:,idx]
    coef=v*np.exp(-1j*np.angle(v[0]))*np.sqrt((2*np.arange(len(v))+5)/32)
    psi=(y*y-1)**2*radial(e,w,sraw,vals[idx]+aw**2-4*aw,y.c[0,0],d,offset)*harmonic(u,coef)

    # Constant boost l -> eps l of the exact Kinnersley tetrad. The Hertz
    # normalization is set at the horizon; EPS-independent scaling cancels
    # from the derivative test since the leading sphere flux vanishes.
    den=np.sqrt(2.)*(r+1j*a*u)
    qt=(a*(y-1)*(r+1+e)-e*eta*(r*r+a*a))/d
    ell=[(2*(1+e)-a*a*st*st+a*st*st*e*e*eta)/d,-2*sigma*d/(y*y-1),0,-e*a*st*st]
    mv=[-1j*st*qt/den,0,-sigma/den,-1j*(r*r+a*a)*st/den]
    rho0=-1/(r-1j*a*u)
    rho=e*rho0
    beta=-rho0.conjugate()*u/st/(2*np.sqrt(2.))
    pi=1j*a*rho0**2*st/np.sqrt(2.)
    tau=-1j*a/sigma*st/np.sqrt(2.)
    alb=pi.conjugate()-beta
    kval=-1j*sraw+w*(y-1)*(2+e*(y+1))
    def Dl(f):
        return f.derivative(0)/d-2j*kval/(y*y-1)*f
    def Dm(f):
        return (f.derivative(1)+(aw*st-2/st)*f)/den
    ang=Dm(psi)+(4*beta+3*tau)*psi
    rad=Dl(psi)+3*rho*psi
    ll=Dm(ang)+(alb+3*beta-tau)*ang
    mm=Dl(rad)-rho*rad
    lm=Dl(ang)+(rho.conjugate()-rho)*ang+Dm(rad)+(3*beta-alb-pi.conjugate()-tau)*rad
    cov=matrix(lambda i,j: ell[i]*ell[j]*ll+mv[i]*mv[j]*mm-
               (ell[i]*mv[j]+mv[i]*ell[j])*lm/2)
    return data(cov,-freq,2j,count)


def run():
    _,_,delta,eta,_=constants()
    count=32
    node,weights=special.roots_legendre(count)
    with (HERE/"kerr_parent_flux.csv").open("w",newline="") as stream:
        out=csv.writer(stream)
        out.writerow("frequency radius eps fixed_flux_over_eps full_flux_over_eps exact_clock_over_eps max_linear_residual area_ratio".split())
        for radius in (2.,5.):
            x,u,st=coordinates(radius,node)
            bg0=data(kerr(x,u,st,0,eta),0,0,count)
            fixed,_,_,_=contractions(bg0,node,weights,radius)
            c=data(matrix(lambda i,j: (1+u*u)*(i==j==0)),-1,0,count)
            for e in (0.01,0.005,0.0025,0.00125,0.000625,0.0003125,0.00015625):
                spin=np.sqrt(1-e**2)
                d=1+e*eta
                predicted=(0.5-1j*delta)*d+2j
                kap=e/(2*(1+e))
                bg=data(kerr(x,u,st,e,eta),0,0,count)
                inv=np.linalg.inv(bg[0])
                k=np.array([1,-(radius+1),0,2])
                sigma=(1+e*d*radius)**2+spin**2*node**2
                measure=4*np.pi*weights*(1+e)*sigma
                def actual(t):
                    return measure @ np.einsum("na,nab,b->n",inv[:,1],t,k)
                resp=actual(einstein(bg,c)[1]).real/e
                freq=[("fixed",predicted,spin/(1+e)-1j*kap*predicted)]
                if e in (0.01,0.005,0.0025):
                    s,w,_=pole(e,0,predicted,20,int(85/e))
                    freq.append(("QNM",s,w))
                for label,s,w in freq:
                    h=finite_parent(x,u,st,e,eta,s,w,count,0.06)
                    ev=einstein(bg,h,tuple(v.conj() for v in h))
                    lin=np.max(abs(ev[1]))/np.max(abs(h[0]))
                    source=-ev[3]
                    raw=fixed(source).real/e
                    cur=actual(source).real/e
                    out.writerow((label,radius,e,raw,cur,resp,lin,measure.sum()/(4*np.pi*weights*(1+node**2)).sum()))
                    print(label,radius,e,f"fixed/e={raw:.9f} exact/e={cur:.9f} clock/e={resp:.9f} |Lh|/|h|={lin:.2g}",flush=True)
                    assert lin<3e-8

if __name__=="__main__":
    run()
