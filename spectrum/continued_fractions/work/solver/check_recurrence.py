"""Recover recurrence polynomials from both Teukolsky ODEs with exact algebra."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sympy as sp


def check():
    x,d,w,s,sigma,lam,c,A=sp.symbols("x d w s sigma lambda c A")
    I=sp.I
    rp=1+d/2
    r=rp+d*x/(1-x)
    delta=d**2*x/(1-x)**2
    K=d*sigma+w*(r**2-rp**2)
    xi=-s-I*sigma
    nu=1+2*s-2*I*w
    pref=xi/x-nu/(1-x)+I*w*d/(1-x)**2
    leading=x*(1-x)**2
    first=(1-x)*(s+1+(s-1)*x)
    potential=(K**2-2*I*s*(r-1)*K)/delta+4*I*s*w*r-lam
    d0=1-s-2*I*sigma
    d1=-4+4*I*(sigma+rp*w)
    d2=3+s-2*I*sigma-4*I*w
    e0=-1-s+2*I*(sigma+w*rp)+8*sigma*w*rp-lam
    e1=(1+s-2*I*sigma)*(1-4*I*w)
    radial=[
        sp.cancel(2*leading*pref+first-d0-d1*x-d2*x*x),
        sp.cancel(leading*(pref**2+sp.diff(pref,x))+first*pref+potential-e0-e1*x),
        sp.cancel(d0+d1+d2-2*I*w*d),
    ]
    # j^(-1/2) root-ratio expansion matched at orders j and sqrt(j).
    u2=-2*I*w*d; a1=d0+1; c1=d2-3
    v=s-sp.Rational(3,4)-2*I*rp*w
    radial.append(sp.cancel(a1-c1-u2+2*v-sp.Rational(1,2)))
    assert radial==[0]*4,radial
    y=sp.symbols("y")
    sphere=0
    sw=-2
    for m in range(-6,7):
        p=sp.Rational(abs(m-sw),2); q=sp.Rational(abs(m+sw),2)
        h=p+q
        logder=c+p/y-q/(2-y)
        V=c**2*(y-1)**2-2*c*sw*(y-1)+sw+A-(m+sw*(y-1))**2/(y*(2-y))
        ang0=sp.cancel(y*(2-y)*(logder**2+sp.diff(logder,y))-2*(y-1)*logder+V)
        expect=A+sw*(sw+1)-h*(h+1)+c**2+2*c*(2*p+1+sw)-2*c*(h+1+sw)*y
        ang1=sp.cancel(2*y*(2-y)*logder-2*(y-1))
        assert sp.cancel(ang0-expect)==0 and sp.cancel(ang1-2*(2*p+1)-(4*c-2*h-2)*y+2*c*y**2)==0
        sphere+=1
    print("Radial transformed first/zeroth coefficients and both tail identities:",radial)
    print("Angular transformed first/zeroth coefficients: zero for every m in -6..6,",sphere,"pairs.")


if __name__=="__main__":
    check()
