"""Metric and separated Hertz fields in advanced coordinates (t,x,theta,phi).
Taylor coefficients in x and theta supply spacetime derivatives. Only the two
explicit CCK differential operators and Kerr's advanced line element are inputs.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
from math import factorial
import numpy as np
from scipy import special
from spectrum import constants

ORDER = 4
KEYS = [(i, n-i) for n in range(ORDER+1) for i in range(n+1)]


class Jet:
    """Normalized bivariate Taylor series, with all polar nodes vectorized."""
    __array_priority__ = 1000

    def __init__(self, coefficients):
        self.c = coefficients

    @classmethod
    def value(cls, v):
        return v if isinstance(v, Jet) else cls({(0, 0): v})

    def __add__(self, other):
        d = self.c.copy()
        for k, v in self.value(other).c.items():
            d[k] = d.get(k, 0)+v
        return Jet(d)

    __radd__ = __add__

    def __neg__(self):
        return Jet({k:-v for k,v in self.c.items()})

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        d = {}
        for (i,j), a in self.c.items():
            for (k,l), b in self.value(other).c.items():
                if i+j+k+l <= ORDER:
                    key = i+k, j+l
                    d[key] = d.get(key,0) + a*b
        return Jet(d)

    __rmul__ = __mul__

    def __pow__(self, power):
        if power == 0:
            return self.value(1)
        if power == 1:
            return self
        if power == 2:
            return self*self
        base = self.c[0,0]
        rem = Jet({k:v/base for k,v in self.c.items() if k != (0,0)})
        term, total = self.value(1), self.value(1)
        for k in range(1,ORDER+1):
            term = term*rem*((power-k+1)/k)
            total = total+term
        return total * base**power

    def __truediv__(self, other):
        return self * (self.value(other)**-1)

    def __rtruediv__(self, other):
        return self**-1 * other

    def conjugate(self):
        return Jet({k:np.conjugate(v) for k,v in self.c.items()})

    def derivative(self, axis):
        result = {}
        for (i,j), value in self.c.items():
            if axis == 0 and i:
                result[i-1,j] = i*value
            if axis == 1 and j:
                result[i,j-1] = j*value
        return Jet(result)


def coordinates(radius, nodes):
    x = Jet({(0,0):float(radius),(1,0):1.0})
    u = np.asarray(nodes)
    sine = np.sqrt((1-u)*(1+u))
    cos_series=(u,-sine,-u,sine,u)
    sin_series=(sine,u,-sine,-u,sine)
    return (x, Jet({(0,j):v/factorial(j) for j,v in enumerate(cos_series)}),
            Jet({(0,j):v/factorial(j) for j,v in enumerate(sin_series)}))


def data(tensor, time, azimuth, count):
    """Field, gradient, Hessian, with derivative indices first after node."""
    h=np.zeros((count,4,4),complex)
    grad=np.zeros((count,4,4,4),complex)
    hess=np.zeros((count,4,4,4,4),complex)
    for a in range(4):
        for b in range(4):
            c = Jet.value(tensor[a][b]).c
            h[:,a,b] = c.get((0,0),0)
            grad[:,1,a,b] = c.get((1,0),0)
            grad[:,2,a,b] = c.get((0,1),0)
            hess[:,1,1,a,b] = 2*c.get((2,0),0)
            hess[:,1,2,a,b] = hess[:,2,1,a,b] = c.get((1,1),0)
            hess[:,2,2,a,b] = 2*c.get((0,2),0)
    for d, weight in ((0,time),(3,azimuth)):
        grad[:,d] = weight*h
    for d, weight in ((0,time),(3,azimuth)):
        hess[:,d] = hess[:,:,d] = weight*grad
    return h,grad,hess


def matrix(component):
    return [[component(a,b) for b in range(4)] for a in range(4)]


def kerr(x,u,st,eps,eta):
    w, area = 1+u*u,st*st
    d = 1+eps*eta
    a = np.sqrt(1-eps**2)
    r = 1+eps*d*x
    sigma = r*r + (a*u)**2
    p = [(2*(1+eps)-a*a*area+a*area*eps**2*eta)/d,0,0,-eps*a*area]
    q = [(a*(d*x-1)*(r+1+eps)-eps*eta*(r*r+a*a))/d,0,0,r*r+a*a]
    return matrix(lambda i,j: -(d*d*x*x-1)/sigma*p[i]*p[j]
                  + d*(p[i]*(j==1)+p[j]*(i==1))
                  +area/sigma*q[i]*q[j] + sigma*(i==j==2))


def correction(x,u,st,eta):
    w=1+u*u
    p, dp = [w,0,0,0],[2,0,0,-st*st]
    q, dq = [2*(x-1),0,0,2],[x*x-1,0,0,2*x]
    def comp(i,j):
        return ((x*x-1)/w*(2*x/w*p[i]*p[j]-dp[i]*p[j]-p[i]*dp[j])
                +dp[i]*(j==1)+dp[j]*(i==1)+2*x*(i==j==2)
                +st*st/w*(dq[i]*q[j]+q[i]*dq[j]-2*x/w*q[i]*q[j])
                -2*eta*w*(i==j==0))
    return matrix(comp)


def harmonic(u, coef):
    base = u.c[0,0]
    du = Jet({k:v for k,v in u.c.items() if k!=(0,0)})
    value=Jet.value(0)
    for k in range(ORDER+1):
        deriv = sum(coef[n]*special.poch(n+5,k)*2.**-k*
                    special.eval_jacobi(n-k,k,4+k,base)
                    for n in range(k,len(coef)))
        term = Jet.value(deriv/factorial(k))
        for _ in range(k):
            term = term*du
        value += term
    return (1+u)**2 * value


def hertz(x,u,st,s,m,psi):
    """Apply the ingoing radiation gauge Hertz map to a separated amplitude."""
    rt2=np.sqrt(2.)
    w, d = 1+u*u, x*x-1
    l = [w,-2*w/d,0,0]
    mf = rt2*st/(1j-u)
    mv = [(x-1)*mf,0,1j*(1j+u)/rt2,mf]
    beta=1j*u/(2*rt2*st*(1j-u))
    tau=-1j*st/(rt2*w)
    pib=(-1j*st/(rt2*(1j+u)**2)).conjugate()
    alb=((u/st-1j*(st+1/st))/(2*rt2*(1j+u)**2)).conjugate()

    def along_l(v):
        return v.derivative(0) + (-2*s/d-2j*m/(x+1))*v

    def along_m(v):
        return (v.derivative(1)-m*w/(2*st)*v)/(rt2*(1+1j*u))

    op = along_m(psi)+(4*beta+3*tau)*psi
    lp = along_l(psi)
    ll = along_m(op)+(alb+3*beta-tau)*op
    mm = along_l(lp)
    lm = along_l(op)+along_m(lp)+(3*beta-alb-pib-tau)*lp
    return matrix(lambda i,j: l[i]*l[j]*ll+mv[i]*mv[j]*mm
                  -(l[i]*mv[j]+mv[i]*l[j])*lm/2)


def parents(x,u,st,count,delta,coeff):
    s=0.5+1j*(2-delta)
    fields=[]
    for sign in (1,-1):
        m=2*sign
        weight=s if sign==1 else s.conjugate()
        exponent=2.5-1j*sign*(2+delta)
        # On the smooth fundamental C=B in the ingoing hypergeometric solution.
        radial=(x*x-1)**2*((x+1)/2)**(-exponent)
        amplitude=hertz(x,u,st,weight,m,radial*harmonic(sign*u,coeff))
        field=data(amplitude,-weight,1j*m,count)
        fields.append(field if sign==1 else tuple(v.conj() for v in field))
    return fields

