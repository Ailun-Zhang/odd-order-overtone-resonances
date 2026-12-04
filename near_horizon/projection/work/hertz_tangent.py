'Exact first-order evaluation of the IRG Hertz map on either smooth rung.'
import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
from functools import lru_cache
from radial import Rung, angular
from fields import Jet, ORDER, data, matrix, harmonic
import numpy as np
from scipy import linalg


def logjet(x):
    val = x.c[0,0]
    rem = (x-val)/val
    term,ans = Jet.value(1),Jet.value(np.log(val))
    for j in range(1,ORDER+1):
        term = term*rem
        ans += (-1.)**(j-1)/j*term
    return ans


class Dual:
    __array_priority__ = 2000
    def __init__(self,v,d=0):
        self.v,self.d = Jet.value(v),Jet.value(d)
    @staticmethod
    def cast(x):
        return x if isinstance(x,Dual) else Dual(x)
    def __add__(self,x):
        x = self.cast(x)
        return Dual(self.v+x.v,self.d+x.d)
    __radd__ = __add__
    def __neg__(self):
        return Dual(-self.v,-self.d)
    def __sub__(self,x):
        return self+-self.cast(x)
    def __rsub__(self,x):
        return -self+x
    def __mul__(self,x):
        x = self.cast(x)
        return Dual(self.v*x.v,self.d*x.v+self.v*x.d)
    __rmul__ = __mul__
    def __pow__(self,k):
        return Dual(self.v**k,k*self.v**(k-1)*self.d)
    def __truediv__(self,x):
        return self*self.cast(x)**-1
    def __rtruediv__(self,x):
        return self**-1*x
    def conjugate(self):
        return Dual(self.v.conjugate(),self.d.conjugate())
    def derivative(self,k):
        return Dual(self.v.derivative(k),self.d.derivative(k))


@lru_cache(maxsize=2)
def params(n):
    rung = Rung(-2,n)
    free,mu,mu2 = angular(-2,22)
    ev,vs = linalg.eigh(free-4*mu-mu2)
    v = vs[:,0]*np.sign(vs[0,0])
    dv = rung.dw*(vs[:,1:]@((vs[:,1:].T@(-4*mu-2*mu2)@v)/(ev[0]-ev[1:])))
    dv -= 1j*(dv[0]/v[0]).imag*v
    norm = np.sqrt((2*np.arange(len(v))+5)/32)
    return rung,norm*v,norm*dv


def metric(grid,n):
    rung,coef,dcoef = params(n)
    xx,co,si = grid.coord
    x,u,st = Dual(xx),Dual(co),Dual(si)
    e = Dual(0,1)
    d = Dual(1,rung.eta)
    w = Dual(1,rung.dw)
    h = Dual(rung.h,rung.dh)
    v = d*x
    y = (v-1)/2
    t = 1+y
    poly = 1+rung.k*y/t
    explicit = rung.log*logjet(t.v)*poly.v+rung.lin*y.v+rung.rat*(y.v/t.v)
    rad = t**rung.a*(poly+Dual(0,explicit))
    psi = (v*v-1)**2*rad*Dual(harmonic(co,coef),harmonic(co,dcoef))
    r = 1+e*v
    sigma = r*r+u*u
    den = np.sqrt(2.)*(r+1j*u)
    qt = ((v-1)*(r+1+e)-e*rung.eta*(r*r+1))/d
    ell = [(2*(1+e)-st*st)/d,-2*sigma*d/(v*v-1),0,-e*st*st]
    mv = [-1j*st*qt/den,0,-sigma/den,-1j*(r*r+1)*st/den]
    rho0 = -1/(r-1j*u)
    rho = e*rho0
    beta = -rho0.conjugate()*u/(2*np.sqrt(2.)*st)
    pi = 1j*rho0**2*st/np.sqrt(2.)
    tau = -1j*st/(np.sqrt(2.)*sigma)
    alb = pi.conjugate()-beta
    kval = -1j*h+w*(v-1)*(2+e*(v+1))
    def dl(f):
        return f.derivative(0)/d-2j*kval/(v*v-1)*f
    def dm(f):
        return (f.derivative(1)+(w*st-2/st)*f)/den
    ang = dm(psi)+(4*beta+3*tau)*psi
    rr = dl(psi)+3*rho*psi
    ll = dm(ang)+(alb+3*beta-tau)*ang
    mm = dl(rr)-rho*rr
    lm = dl(ang)+(rho.conjugate()-rho)*ang+dm(rr)+(3*beta-alb-pi.conjugate()-tau)*rr
    cov = matrix(lambda i,j:ell[i]*ell[j]*ll+mv[i]*mv[j]*mm-(ell[i]*mv[j]+mv[i]*ell[j])*lm/2)
    return tuple(data(matrix(lambda i,j:getattr(cov[i][j],slot)),-rung.h,2j,grid.count)
                 for slot in ("v","d"))
