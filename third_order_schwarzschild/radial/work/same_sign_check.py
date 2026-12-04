"""External cubic normalization control: three positive-frequency parents, L=m=6.

This uses the same Einstein and Bondi extraction algorithms as the 22 target.
The additional reference is Chen & Xie 2610.27048v2, Table II.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


from functools import lru_cache
import numpy as np
import sys
from numpy.polynomial import polynomial as poly
from phase_source import (coefficients, interval, ring, first_metric, fourier_mode,
                          projections, quadrature, background, metric_fields, factored_masters)
from coupled_metric import HERE, OMEGA, write_table
from curvature import ZERO, ORDERS, einstein
from projections import master_source
from bondi import LaurentSphere, first, second_fields, rate, emm, KC
from projections import project
sys.path.insert(0,str(HERE/"resolvent"))
from multidomain import MultiDomain

W=3*OMEGA
REF=.040344314019-.006534012981j


def highest(grid,angular=12):
    u,weight=quadrature(angular)
    r=grid.r
    h=first_metric(grid,u,1)
    g={ZERO:background(np.repeat(r,len(u)),np.tile(u,len(r))),
       (1,0):h,(0,1):h}
    quad=einstein(g,ORDERS[:-1])
    q=projections(r,u,weight,-quad[2,0],4,4)
    z=factored_masters(4,4,r)
    dz=factored_masters(4,4,r,derivative=1)+2j*OMEGA*grid.hp*z
    vals=metric_fields(grid,(4,4),q,z,dz)
    jets=[]
    for v in vals:
        d=grid.dr(2*OMEGA,v)
        jets.append([v,d,grid.dr(2*OMEGA,d)])
    h2=fourier_mode(4,4,2*OMEGA,np.array(jets),u)
    g[2,0]=h2
    g[1,1]=tuple(2*v for v in h2)
    cubic=einstein(g,ORDERS)
    q=projections(r,u,weight,-cubic[2,1]/3,6,6)
    dq={k:grid.dr(W,v) for k,v in q.items()}
    return r*r*master_source(r,6,W,q,dq)[0]


def pen(sig,c):
    n=20
    v=(42+3*sig+4.5*sig**2/n+2.25*sig**3/n**2)/(1+1.5*sig/n)**2
    out=0
    for j,cc in c.items():
        s=cc*(2/sig)**j
        out+=s*(j*(j+1)*(1-sig)-j*(2-3*sig-4j*W*(1-2*sig**2)/sig)
                +8j*W*sig+16*W*W*(1+sig)-v)
    return out


def scri_data(rho=.021,na=18):
    """All-positive cubic Lie shift and news contact, with an independent raw scri source."""
    s=LaurentSphere(rho,48,na,parent_degree=18,second_degree=12)
    parents={k:first(s,mirror=k==(0,1)) for k in [(1,0),(0,1)]}
    _,h,xi,b=parents[1,0]
    h2=second_fields(s,parents)[2,0]
    k=-1j*OMEGA
    L=lambda f,n:s.lie(xi,k,2,f,n*k,2*n)
    c1=b[:,:,2:,2:]
    tr=np.einsum("xab,nxbc,xcd,nxda->nx",s.inv_omega,c1,s.inv_omega,c1)/(2*s.r[:,None]**2)
    xi2,b2=s.to_bondi(h2-L(h+b,1)/2,2*k,4,tr)
    j3=-L(h2,2)+L(L((2*h+b)/6,1),2)-s.lie(xi2,2*k,4,b,k,2)
    shift=s.master(j3,3*k,6,6)
    phase=s.f**(-12*k)
    c={j:s.coeff(phase*shift,-j) for j in range(4)}
    a=s.coeff(c1,-1); bb=s.coeff(b2[:,:,2:,2:],-1)
    prod=2*s.projected_tensor_product(a[None],bb[None],6,6)[0]
    contact=(2*k/3-3*k)*prod/(42*40)
    # Direct curvature source near infinity, in the outgoing null chart.
    met={ZERO:s.g0(),(1,0):h,(0,1):h,(2,0):h2,(1,1):2*h2}
    jets={}
    for ij,gg in met.items():
        p=sum(ij)
        d=s.deriv(gg,p*k,2*p)
        dd=s.deriv(d,p*k,2*p)
        jets[ij]=tuple(x.reshape((-1,)+x.shape[2:]) for x in (gg,d,dd))
    tensor=-einstein(jets,ORDERS)[2,1].reshape((s.n,na,4,4))/3
    f=s.f[:,None]
    t=tensor.copy()
    t[:,:,1,1]=tensor[:,:,1,1]-2*tensor[:,:,0,1]/f+tensor[:,:,0,0]/f**2
    t[:,:,0,1]=t[:,:,1,0]=tensor[:,:,0,1]-tensor[:,:,0,0]/f
    t[:,:,1,2:]=t[:,:,2:,1]=tensor[:,:,1,2:]-tensor[:,:,0,2:]/f[:,:,None]
    q=projections(s.r,s.u,s.w,t,6,6)
    dq={kk:s.dr(v)-3*k*v/s.f for kk,v in q.items()}
    regular=s.r*s.r*phase*master_source(s.r,6,W,q,dq)[0]+pen(2*s.x,c)
    endpoint=np.array([s.coeff(regular,i)/2**i for i in range(8)])
    return c,contact,endpoint


def calculation(angle,nd,c,contact,endpoint):
    gg=MultiDomain(6,"even",angle,nd,boundaries=(0,.10,.35,.7,1.))
    # Cauchy means give derivatives inside the disk of convergence. The horizon
    # data have an independent Taylor expansion and scri has its local expansion.
    circle=ring(0,.25,80)
    hh=highest(circle)+pen(1-circle.y,c)
    horizon=np.fft.fft(hh)[:17]/(len(hh)*.25**np.arange(17))
    vals=[]
    for sig in gg.sigma:
        y=1-sig
        if abs(y)<.16: val=poly.polyval(y,horizon)
        elif abs(sig)<.04: val=poly.polyval(sig,endpoint)
        else:
            radius=.18*min(abs(y),abs(1-y),1-abs(y))
            circle=ring(y,radius,26)
            val=np.mean(highest(circle)+pen(1-circle.y,c))
        vals.append(val)
    z=np.sqrt(42*40)/2*(gg.outgoing(W,gg.source_rhs(np.array(vals)))+contact)
    return dict(angle_deg=angle,panel_degree=nd,re=z.real,im=z.imag,ref_re=REF.real,
                ref_im=REF.imag,abs_difference=abs(z-REF),relative_difference=abs(z/REF-1))


if __name__=="__main__":
    c,d,ss=scri_data()
    print("local counterterms and contact",c,d,flush=True)
    rows=[]
    for angle,nd in [(45.,12),(55.,16),(50.,20)]:
        row=calculation(angle,nd,c,d,ss)
        rows.append(row)
        print(row,flush=True)
        write_table("cubic_same_sign_validation.csv",rows)
