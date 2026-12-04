"""Spherical tensor projection, quadratic source and cubic source callback.

Coordinate order (t,r,u=cos(theta),phi), sphere orientation epsilon_{u phi}=-1.
The API returns ordinary Schwarzschild-coordinate Fourier coefficients at t=0;
the radial hyperboloidal phase has NOT been divided out.
"""
from functools import lru_cache
from math import factorial
import numpy as np
import sympy as sp
from curvature import ZERO, ORDERS, einstein, metric_jet
from radial import OMEGA, rw_radial

U=sp.symbols("u", real=True)
S=1-U**2
FIELDS=("Qtt","Qtr","Qrr","Qt","Qr","Qb","Qsharp","Pt","Pr","P")


@lru_cache(None)
def ylm(l,m):
    if m<0:
        return (-1)**m*ylm(l,-m)
    norm=sp.sqrt(sp.Rational((2*l+1)*factorial(l-m),4*factorial(l+m))/sp.pi)
    return sp.simplify(norm*sp.assoc_legendre(l,m,U))


@lru_cache(None)
def angular_jet(expr):
    return sp.lambdify(U,[expr,sp.diff(expr,U),sp.diff(expr,U,2)],"numpy",cse=True)


@lru_cache(None)
def sphere(l,m):
    y=ylm(l,m)
    v=sp.diff(y,U)
    w=sp.I*m*y
    huu=sp.diff(y,U,2)-U*v/S
    hup=sp.I*m*(v+U*y/S)
    hpp=-m*m*y-U*S*v
    lam=l*(l+1)
    expr=(y,v,w,w/S,-S*v,huu+lam*y/(2*S),hup,hpp+lam*S*y/2,
          hup/S,(hpp/S-S*huu)/2,-S*hup)
    return sp.lambdify(U,expr,"numpy",cse=True)


def background(r,u):
    f=1-2/r
    f1=2/r**2; f2=-4/r**3
    a1=(1,0,0); r2=(r*r,2*r,2)
    return metric_jet(u,[(0,0,(-f,-f1,-f2),a1),
                          (1,1,(1/f,-f1/f**2,2*f1**2/f**3-f2/f**2),a1),
                          (2,2,r2,angular_jet(1/S)(u)),(3,3,r2,angular_jet(S)(u))])


def even_metric(u, l, m, omega, radial):
    """RW even radial list: h_tt,h_tr,h_rr,r²K, each [value,dr,drr]."""
    y=ylm(l,m)
    j=angular_jet(y)(u)
    return metric_jet(u,[(0,0,radial[0],j),(0,1,radial[1],j),
                         (1,1,radial[2],j),(2,2,radial[3],angular_jet(y/S)(u)),
                         (3,3,radial[3],angular_jet(S*y)(u))],omega,m)


def odd_metric(u,l,m,omega,radial):
    """RW odd radial list: h_t,h_r, each [value,dr,drr]; h_2=0."""
    y=ylm(l,m)
    xu=angular_jet(sp.I*m*y/S)(u)
    xp=angular_jet(-S*sp.diff(y,U))(u)
    return metric_jet(u,[(0,2,radial[0],xu),(0,3,radial[0],xp),
                         (1,2,radial[1],xu),(1,3,radial[1],xp)],omega,m)


def project(r,u,weights,source,l,m):
    """Martel-Poisson Q and P with input S_lower=8 pi T_eff_lower."""
    f=1-2/r; s=1-u*u
    gi=np.column_stack((np.full_like(u,-1/f,dtype=complex),np.full_like(u,f,dtype=complex),s/r**2,1/(r*r*s)))
    up=source*gi[:,:,None]*gi[:,None,:]
    y,yu,yp,xu,xp,yuu,yup,ypp,xuu,xup,xpp=sphere(l,m)(u)
    w=2*np.pi*weights
    def scalar(a):
        return np.sum(w*a*np.conjugate(y))
    def vector(a,eu,ep):
        return np.sum(w*(up[:,a,2]*np.conjugate(eu)+up[:,a,3]*np.conjugate(ep)))
    def tensor(vuu,vup,vpp):
        return np.sum(w*(up[:,2,2]*np.conjugate(vuu)+2*up[:,2,3]*np.conjugate(vup)
                         +up[:,3,3]*np.conjugate(vpp)))
    result={k:0j for k in FIELDS}
    result.update(Qtt=scalar(up[:,0,0]),Qtr=scalar(up[:,0,1]),Qrr=scalar(up[:,1,1]),
                  Qb=r*r*scalar(up[:,2,2]/s+up[:,3,3]*s))
    lam=l*(l+1)
    if l>=1:
        vec=2*r*r/lam
        result.update(Qt=vec*vector(0,yu,yp),Qr=vec*vector(1,yu,yp),
                      Pt=vec*vector(0,xu,xp),Pr=vec*vector(1,xu,xp))
    if l>=2:
        t=2*r**4/(lam*(lam-2))
        result.update(Qsharp=2*t*tensor(yuu,yup,ypp),P=t*tensor(xuu,xup,xpp))
    return result


@lru_cache(None)
def quadrature(order):
    return np.polynomial.legendre.leggauss(order)


def tensor_coefficients(r, angle_order=12, radial_order=40, second=None, cubic=False):
    """For physical parent with unit r h_22; callback second(r,u)->{(2,0):jet,(1,1):jet}.

    Return positive covariant Einstein coefficients. An omitted second-order
    field in cubic mode gives the direct h1^3 contribution only.
    """
    u,_=quadrature(angle_order)
    h=even_metric(u,2,2,OMEGA,rw_radial(r,radial_order))
    metric={ZERO:background(r,u),(1,0):h,(0,1):tuple(v.conj() for v in h)}
    if second is not None:
        metric.update(second(r,u))
    return einstein(metric,ORDERS if cubic else ORDERS[:-1])


def quadratic_projections(r,angle_order=12,radial_order=40):
    """Map channel (l,m) -> {Qtt,Qtr,Qrr,Qt,Qr,Qb,Qsharp,Pt,Pr,P}."""
    u,w=quadrature(angle_order)
    g=tensor_coefficients(r,angle_order,radial_order)
    out={(l,0):project(r,u,w,-g[1,1],l,0) for l in range(5)}
    out[4,4]=project(r,u,w,-g[2,0],4,4)
    return out


def cubic_projection(r,second,angle_order=12,radial_order=40):
    """Polar-22 effective source after including the supplied second-order metrics."""
    u,w=quadrature(angle_order)
    g=tensor_coefficients(r,angle_order,radial_order,second,cubic=True)
    return project(r,u,w,-g[2,1],2,2)


def master_source(r,l,omega,q,dq):
    """Covariant MP (Box_2-V) source in Schwarzschild coordinates, given dQ/dr.

    Multiply by f for the usual tortoise wave equation. Valid for l>=2 and
    conserved Q/P. Return (even Zerilli-Moncrief, odd Cunningham-Price-Moncrief).
    """
    if l<2:
        raise ValueError("Radiative master source requires l>=2")
    f=1-2/r; fp=2/r**2; lam=l*(l+1); mu=lam-2; L=mu+6/r
    tr=f*q["Qtt"]-q["Qrr"]/f
    dtr=fp*q["Qtt"]+f*dq["Qtt"]-dq["Qrr"]/f+fp*q["Qrr"]/f**2
    even=(4*q["Qr"]/L-q["Qsharp"]/r+2/(lam*L)
          *(2*r*r*f*dtr+24*q["Qrr"]/L+2*r*f*q["Qb"]
            -r/L*(mu*(mu-2)+12*(mu-3)/r+84/r**2)*tr))
    odd=2*r/mu*(-1j*omega*q["Pr"]/f+f*dq["Pt"]+fp*q["Pt"])
    return even,odd

