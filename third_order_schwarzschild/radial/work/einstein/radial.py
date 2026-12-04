"""Physical first-order l=m=2 Zerilli and RW-gauge metric, M=1.

r_* = r + 2 log(r/2-1), h = r + 2 log(r/2) - 2 log(1-2/r).
Psi(t,r) = exp[-i omega(t-h)] y(f).  sqrt(6) y(f=1) = 1.
"""
from functools import lru_cache
import numpy as np
from numpy.polynomial import chebyshev as cheb
from numpy.polynomial import Polynomial
import sympy as sp

OMEGA = 0.37367168441804184-0.08896231568893570j

def height(r):
    return r+2*np.log(r/2)-2*np.log1p(-2/r)


def ode_coeff(x):
    """A y''+B y'+C y=0 after dividing Zerilli by dx/dr_*, x=f."""
    s=1-x
    q=x*s**2/2
    b=1-2*s*s
    n=2
    pot_over_q=(8*n*n*(n+1)+12*n*n*s+18*n*s*s+9*s**3)/(2*(2*n+3*s)**2)
    return q, s*(1-3*x)/2+2j*OMEGA*b, 4j*OMEGA*s+8*OMEGA**2*(1+s)-pot_over_q


@lru_cache(None)
def radial_coefficients(order=40):
    x=(1-np.cos(np.pi*np.arange(order+1)/order))/2
    p=2*x-1
    basis=cheb.chebvander(p,order)
    def derivative(j):
        dc=cheb.chebder(np.eye(order+1),m=j,scl=2,axis=0)
        return cheb.chebvander(p,order-j)@dc
    a,b,c=ode_coeff(x)
    operator=a[:,None]*derivative(2)+b[:,None]*derivative(1)+c[:,None]*basis
    # One redundant homogeneous equation is replaced by the strain normalization.
    matrix=operator.copy()
    matrix[order//2]=basis[-1]
    rhs=np.zeros(order+1,complex)
    rhs[order//2]=1/np.sqrt(6)
    coeff=np.linalg.solve(matrix,rhs)
    return coeff,float(np.max(np.abs(operator@coeff)))


def regular_parent(r, order=40):
    x=1-2/r
    p=2*x-1
    coeff=radial_coefficients(order)[0]
    return cheb.chebval(p,coeff),cheb.chebval(p,cheb.chebder(coeff,scl=2))


@lru_cache(None)
def frobenius_coefficients(count=140):
    """Independent horizon Taylor series, normalized at f=0."""
    x=Polynomial([0,1]); s=1-x
    den=2*(4+3*s)**2
    a=x*s*s*den/2
    b=(s*(1-3*x)/2+2j*OMEGA*(1-2*s*s))*den
    c=(4j*OMEGA*s+8*OMEGA**2*(1+s))*den-(96+48*s+36*s*s+9*s**3)
    coeff=[1+0j]
    for k in range(count-1):
        value=0j
        for poly,d in [(a,2),(b,1),(c,0)]:
            for j,v in enumerate(poly.coef):
                m=k-j+d
                if d<=m<=k:
                    factor=(1,m,m*(m-1))[d]
                    value+=v*factor*coeff[m]
        coeff.append(-value/((k+1)*(a.coef[1]*k+b.coef[0])))
    return np.array(coeff)


def parent(r, order=40):
    y,yx=regular_parent(r,order)
    phase=np.exp(1j*OMEGA*height(r))
    f=1-2/r
    hp=(1-2*(2/r)**2)/f
    return phase*y,phase*(2*yx/r**2+1j*OMEGA*hp*y)


@lru_cache(None)
def reconstruction():
    """On-shell algebraic RW-gauge reconstruction and exact radial derivatives."""
    r,w,z,zp=sp.symbols("r w z zp")
    f=1-2/r
    n=sp.Integer(2)
    a=(n*(n+1)*r**2+3*n*r+6)/(r*r*(n*r+3))
    v=2*f*(n*n*(n+1)*r**3+3*n*n*r*r+9*n*r+9)/(r**3*(n*r+3)**2)
    zpp=((v-w*w)*z-f*sp.diff(f,r)*zp)/(f*f)
    def dr(expr):
        return sp.factor(sp.diff(expr,r)+sp.diff(expr,z)*zp+sp.diff(expr,zp)*zpp)
    k=a*z+f*zp
    kprime=dr(k)
    hrr=sp.factor((r*kprime+(n+3/r)/f*((n+1)*z/r-k))/f)
    htr=sp.factor((-sp.I*w)*r*r/(n+1)*(kprime+(r-3)*k/(r*r*f)-f*hrr/r))
    comps=[sp.factor(f*f*hrr),htr,hrr,sp.factor(r*r*k)]
    out=[]
    for val in comps:
        first=dr(val)
        out.extend((val,first,dr(first)))
    return sp.lambdify((r,w,z,zp),out,"numpy",cse=True)


def rw_radial(r,order=40):
    return np.asarray(reconstruction()(r,OMEGA,*parent(r,order)),complex).reshape(4,3)

