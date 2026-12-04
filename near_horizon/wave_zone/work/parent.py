"""Single outgoing strain, s=+2 ORG Hertz radial function, M=1.

Y=Delta^2 R exp(i I) at the future horizon, P=R exp(-i I) at infinity,
I'=K/Delta. Match on the real axis, integrating the outgoing solution from
the upper half plane. The mirrored Hertz angular function supplies H-minus.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import sys
from pathlib import Path
from math import factorial
import numpy as np
from scipy import integrate, linalg, optimize

HERE=Path(__file__).resolve().parent
TRACKS=HERE.parents[1]
sys.path.insert(0,str((_RELEASE_ROOT / 'near_horizon/ward')/"work"))
from spectrum import constants, angular_matrices
from matching_log import smooth
from fields import Jet


class Parent:
    def __init__(self,e,branch="smooth",tol=2e-11,rm=1.5):
        self.e,self.a,self.tol,self.rm=e,np.sqrt(1-e*e),tol,rm
        self.k=e/(2*(1+e))
        _,_,delta,eta,_=constants()
        self.smooth_h=smooth(e,0,20,12,delta,eta)[0]
        self.free,self.x,self.xx=angular_matrices(20)
        h=self.smooth_h
        if branch=="pole":
            h=optimize.newton(lambda q:self.match(q),h,x1=h+0.0001j,tol=2e-12,maxiter=12)
        self.mismatch=self.match(h)

    def match(self,h):
        self.h=h
        e,a=self.e,self.a
        w=self.w=a/(1+e)-1j*self.k*h
        aw=a*w
        vals,vec=linalg.eig(self.free-4*aw*self.x-aw**2*self.xx)
        idx=np.argmin(abs(vals-.54))
        v=vec[:,idx]*np.exp(-1j*np.angle(vec[0,idx]))
        self.ang=v*np.sqrt((2*np.arange(len(v))+5)/(64*np.pi))
        self.lam=vals[idx]-4+aw**2-4*aw
        self.inner_seed()
        self.outer_seed()
        yi,di=self.inner(self.rm)
        yo,do=self.outer(self.rm)
        self.factor=yo/yi
        return self.e*0+(di/yi-do/yo)*(self.rm-1)

    def inner_seed(self):
        e,w,h=self.e,self.w,self.h
        # t=(r-r+)/e. Delta Y''+(-Delta'-2iK)Y'+(-4+6iwr-lambda)Y=0.
        self.b0=-2-2*h
        self.b1=-2-4j*w*(1+e)
        self.b2=-2j*w*e
        self.c0=-4+6j*w*(1+e)-self.lam
        self.c1=6j*w*e
        c=[1.+0j]
        for j in range(30):
            prev=c[j-1] if j else 0.
            c.append(-((j*(j-1+self.b1)+self.c0)*c[j]+
                       ((j-1)*self.b2+self.c1)*prev)/((j+1)*(2*j+self.b0)))
        self.ic=np.array(c)
        t=.055
        val=np.polynomial.polynomial.polyval
        y=val(t,c); dy=t*val(t,np.polynomial.polynomial.polyder(c))
        def rhs(logt,v):
            t=np.exp(logt)
            b=self.b0+t*(self.b1+t*self.b2)
            return v[1],(1-b/(t+2))*v[1]-t*(self.c0+t*self.c1)/(t+2)*v[0]
        end=np.log((self.rm-1-e)/e)
        self.si=integrate.solve_ivp(rhs,(np.log(t),end),[y,dy],method="DOP853",
                  dense_output=True,rtol=self.tol,atol=self.tol*1e-4)
        assert self.si.success

    def inner(self,r):
        t=(r-1-self.e)/self.e
        if t<.056:
            val=np.polynomial.polynomial.polyval
            y,dy=val(t,self.ic),val(t,np.polynomial.polynomial.polyder(self.ic))/self.e
        else:
            y,dy=self.si.sol(np.log(t))
            dy=dy/(self.e*t)
        return y,dy

    def outer_seed(self):
        w,a,lam=self.w,self.a,self.lam
        # P = r^-5 sum c_j/r^j, outgoing normalization rP Delta^2 -> 1/w^2.
        c=[1+0j]
        for j in range(1,26):
            n=-5-(j-1)
            top=(n*(n-1)+6*n-lam)*c[-1]
            if j>=2:
                n+=1
                top+=(-2*n*(n-1)+(-6+2j*(w*a*a-2*a))*n)*c[-2]
            if j>=3:
                n+=1
                top+=a*a*n*(n-1)*c[-3]
            c.append(top/(2j*w*j))
        self.oc=np.array(c)/w**2
        def rhs(r,vec):
            p,dp=vec
            de=(r-1-self.e)*(r-1+self.e)
            k=(r*r+a*a)*w-2*a
            # f=r^5 P removes the leading power at infinity
            b=6*(r-1)+2j*k
            return np.array([dp,(10/r-b/de)*dp+
                         (5*b/r-(10j*w*r-lam)-30*de/r**2)/de*p])
        r0=65.+45j
        rv=55.
        y0=self.asym(r0)
        def leg(z1,z2,y):
            f=integrate.solve_ivp(lambda t,v:(z2-z1)*rhs(z1+(z2-z1)*t,v),
                    (0,1),y,method="DOP853",rtol=self.tol,atol=self.tol*.001)
            assert f.success
            return f.y[:,-1]
        start=leg(r0,rv,y0)
        self.so=integrate.solve_ivp(rhs,(rv,self.rm),start,method="DOP853",
                        dense_output=True,rtol=self.tol,atol=self.tol*.0001)
        assert self.so.success

    def asym(self,r):
        val=np.polynomial.polynomial.polyval
        return val(1/r,self.oc),-val(1/r,np.polynomial.polynomial.polyder(self.oc))/r**2

    def outer(self,r):
        # Y and advanced derivative, with common exp(2 i w height) stripped.
        e,a,w=self.e,self.a,self.w
        zp,zm=r-1-e,r-1+e
        de=zp*zm
        k=(r*r+a*a)*w-2*a
        f,df=self.asym(r) if r>=55 else self.so.sol(r)
        h=r+2*np.log(r)
        logU=np.log1p(-2*e/zm)
        phase_diff=2*w*np.log(zm/r)+((1+e)*w-a)*logU/e
        pre=de**2*np.exp(2j*phase_diff)/r**5
        return pre*f,pre*(df+f*(4*(r-1)/de-5/r+2j*k/de))

    def yjet(self,r,q):
        e,a,w=self.e,self.a,self.w
        if r<self.rm:
            y,dy=self.inner(r)
            scale=self.factor*np.exp(-2j*w*((r+2*np.log(r))-
                            (self.rm+2*np.log(self.rm))))
            # factor = outer(rm) [phase stripped] / inner(rm).
            y,dy=y*scale,dy*scale
        else:
            y,dy=self.outer(r)
        # Compute the local analytic advanced jet. At horizon use the convergent
        # Frobenius series itself, avoiding division by Delta.
        t=(r-1-e)/e if e else np.inf
        if r<self.rm and t<.18:
            return Jet({(j,0):scale*(q/e)**j*np.polynomial.polynomial.polyval(
                t,np.polynomial.polynomial.polyder(self.ic,j))/factorial(j) for j in range(5)})
        k=(-1j*e*self.h)+(r-1-e)*(r+1+e)*w
        de=(r-1-e)*(r-1+e)
        b=-2*(r-1)-2j*k
        bp=-2-4j*w*r
        c=-4+6j*w*r-self.lam
        coeff=[y,dy*q]
        for n in range(3):
            prev=coeff[n-1] if n else 0.
            coeff.append(-((n+1)*(2*(r-1)*n+b)*q*coeff[n+1]+
                          (n*(n-1+bp)+c)*q*q*coeff[n]+
                          ((n-1)*(-2j*w)+6j*w)*q**3*prev)/((n+1)*(n+2)*de))
        return Jet({(j,0):v for j,v in enumerate(coeff)})
