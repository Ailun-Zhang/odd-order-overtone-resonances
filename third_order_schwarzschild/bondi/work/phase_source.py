"""Phase-factored vacuum Einstein sources at arbitrary interior complex radii.

The radial grid supplies d/dy, y=1-2/r. A mirror is analytically continued by
conjugating the parent series coefficients on the real axis before evaluation.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


from functools import lru_cache
import numpy as np
from numpy.polynomial import polynomial as pol
from scipy.fft import dct
from coupled_metric import CHANNELS, DRIVE, FIELDS, OMEGA, freq, metric_fields
from curvature import ZERO, ORDERS, einstein
from projections import background, even_metric, odd_metric, quadrature, sphere, master_source
from radial import reconstruction
from radial_fields import channel, factored_masters


class Grid:
    def __init__(self,y,dy):
        self.y=np.asarray(y)
        self.r=2/(1-self.y)
        self.dy=dy
        self.yp=(1-self.y)**2/2
        self.hp=(1-2*(1-self.y)**2)/self.y

    def dr(self,w,arr):
        return self.yp*self.dy(arr)+1j*w*self.hp*arr


def interval(a,b,n):
    from numpy.polynomial import chebyshev as ch
    x=np.cos(np.pi*np.arange(n+1)/n)
    def dy(v):
        c=dct(v,type=1)/n
        c[[0,-1]]*=.5
        return ch.chebval(x,ch.chebder(c,scl=2/(b-a)))
    return Grid((a+b+(b-a)*x)/2,dy)


def ring(center,radius,n):
    v=radius*np.exp(2j*np.pi*np.arange(n)/n)
    ks=np.fft.fftfreq(n,d=1/n)
    return Grid(center+v,lambda arr: np.fft.ifft(np.fft.fft(arr)*ks)/v)


def fourier_mode(l,m,omega,radial,u):
    """Radial jets have shape (components,3,radii). Flatten the r,angle axes."""
    nr=radial.shape[2]
    expanded=np.repeat(radial,len(u),axis=2)
    return (odd_metric if l%2 else even_metric)(np.tile(u,nr),l,m,omega,expanded)


def projections(r,u,w,tensor,l,m):
    nr,na=len(r),len(u)
    f=1-2/r[:,None]
    si=1-u**2
    gi=np.broadcast_arrays(-1/f,f,si/r[:,None]**2,1/(r[:,None]**2*si))
    inv=np.stack(gi,axis=-1)
    up=tensor.reshape(nr,na,4,4)*inv[:,:,:,None]*inv[:,:,None,:]
    y,yu,yp,xu,xp,yuu,yup,ypp,xuu,xup,xpp=sphere(l,m)(u)
    integ=lambda arr: np.sum((2*np.pi*w)*arr,axis=1)
    scalar=lambda arr: integ(arr*np.conjugate(y))
    def vec(a,du,dp):
        return integ(up[:,:,a,2]*np.conjugate(du)+up[:,:,a,3]*np.conjugate(dp))
    def ten(a,b,c):
        return integ(up[:,:,2,2]*np.conjugate(a)+2*up[:,:,2,3]*np.conjugate(b)
                     +up[:,:,3,3]*np.conjugate(c))
    q={key:np.zeros(nr,complex) for key in FIELDS}
    q.update(Qtt=scalar(up[:,:,0,0]),Qtr=scalar(up[:,:,0,1]),Qrr=scalar(up[:,:,1,1]),
             Qb=r**2*scalar(up[:,:,2,2]/si+si*up[:,:,3,3]))
    lam=l*(l+1)
    if l>=1:
        v=2*r*r/lam
        q.update(Qt=v*vec(0,yu,yp),Qr=v*vec(1,yu,yp),Pt=v*vec(0,xu,xp),Pr=v*vec(1,xu,xp))
    if l>=2:
        v=2*r**4/(lam*(lam-2))
        q.update(Qsharp=2*v*ten(yuu,yup,ypp),P=v*ten(xuu,xup,xpp))
    return q


def first_metric(grid,u,index):
    r=grid.r
    p=channel(4,4)["parent"][:1000]/np.sqrt(6)
    w=OMEGA
    if index==-1:
        p=p.conj()
        w=-w.conjugate()
    v=pol.polyval(grid.y,p)
    dv=grid.yp*pol.polyval(grid.y,pol.polyder(p))+1j*w*grid.hp*v
    z=np.array(reconstruction()(r,w,v,dv)).reshape(4,3,len(r))
    return fourier_mode(2,2*index,w,z,u)


def coefficients(grid,angular=10):
    """Return finite physical compact source, plus its phase-factored MP tensor projections.

    The input and output are RAW RW-based masters. No endpoint subtraction is
    implicit. At this stage the low harmonics use the gauge of coupled_metric.py.
    """
    u,weight=quadrature(angular)
    r=grid.r
    g={ZERO:background(np.repeat(r,len(u)),np.tile(u,len(r))),
       (1,0):first_metric(grid,u,1),(0,1):first_metric(grid,u,-1)}
    second=einstein(g,ORDERS[:-1])
    for l,m in CHANNELS:
        k=(2,0) if m else (1,1)
        w=freq(m)
        q=projections(r,u,weight,-second[k],l,m)
        z=dz=None
        if l>=2:
            z=factored_masters(l,m,r)
            dz=factored_masters(l,m,r,derivative=1)+1j*w*grid.hp*z
        vals=metric_fields(grid,(l,m),q,z,dz)
        jets=[]
        for val in vals:
            dv=grid.dr(w,val)
            jets.append([val,dv,grid.dr(w,dv)])
        h=fourier_mode(l,m,w,np.array(jets),u)
        g[k]=tuple(a+b for a,b in zip(g[k],h)) if k in g else h
    ret=einstein(g,ORDERS)[2,1]
    q=projections(r,u,weight,-ret,2,2)
    dq={key:grid.dr(DRIVE,z) for key,z in q.items()}
    se,_=master_source(r,2,DRIVE,q,dq)
    return r*r*se,q


if __name__=="__main__":
    import csv
    from coupled_metric import DATA
    g=interval(.37,.63,24)
    s,q=coefficients(g)
    print(s[len(g.r)//2],q["Qtr"][len(g.r)//2])
