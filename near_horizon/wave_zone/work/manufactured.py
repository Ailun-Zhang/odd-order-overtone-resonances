"""Test T4, separation, sign and radial boundaries against curvature of an
independently prescribed regular metric. No parent or reported values enter.
A compact pulse has H_{rr}, H_{theta theta} and H_{v,theta} components
in the advanced coordinate basis. Return the exact field on three screens.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from types import SimpleNamespace
from neutral import np,HERE,mesh,basis,source_panel,solve_panels,operator
from fields import Jet,coordinates, matrix, data
from curvature import einstein


def known(md,rval,mu):
    e,a,W=md.e,md.a,2j*md.w.imag
    x,u,s=coordinates(0.,mu)
    r=rval+x
    sn=s*s
    sig=r*r+a*a*u*u
    de=(r-1-e)*(r-1+e)
    l=[1,0,0,-a*sn]; az=[-a,0,0,r*r+a*a]
    bg=data(matrix(lambda i,j:de/sig*l[i]*l[j]-(l[i]*(j==1)+l[j]*(i==1))-
                  sn/sig*az[i]*az[j]-sig*(i==j==2)),0.,0.,len(mu))
    # (R1,R2) endpoints vanish with 9 derivatives, compact support.
    g=(4*(r-1.2)*(4.-r)/2.8**2)**10 if 1.2<rval<4. else Jet.value(0)
    hp=1+2/rval
    phase=1+2j*W*hp*x+((2j*W*hp)**2/2-2j*W/rval**2)*x*x
    h=data(matrix(lambda i,j:g*phase*((i==j==1)*(1+u+2*u**2+u**4)+
           (i==j==2)*sn*(1+u*u)+.3*s*((i==0 and j==2) or (i==2 and j==0)))),
           -1j*W,0,len(mu))
    rhs=-einstein(bg,h)[1]
    R=linear_riemann(bg,h)
    sig0=rval*rval+(a*mu)**2
    st=np.sqrt(1-mu*mu); zero=0*mu
    n=np.array([zero,-.5/sig0,zero,zero]).T
    m=np.array([-1j*a*st,zero,1+zero,-1j/st]).T/(np.sqrt(2)*(rval-1j*a*mu[:,None]))
    raw=np.einsum("na,nb,nc,nd,nabcd->n",n,m,n,m,R)
    f=-raw*(rval-1j*a*mu)**4*(rval-1+e)**3/rval**2
    def contract(a,b):
        return np.einsum("na,nab,nb->n",a,rhs,b)
    return np.array([contract(n,n),contract(n,m),contract(m,m)]),f


def linear_riemann(bg,h):
    """Direct variation of covariant Riemann in arbitrary background coordinates."""
    gi=np.linalg.inv(bg[0])
    def lower(d):
        return (d.swapaxes(1,2)+d.transpose(0,2,3,1)-d)/2
    l0,l1=lower(bg[1]),lower(h[1])
    u0=np.einsum("nrm,nmbc->nrbc",gi,l0)
    u1=np.einsum("nrm,nmbc->nrbc",gi,l1-np.einsum("nab,nbcd->nacd",h[0],u0))
    prod=np.einsum("nmad,nmbc->nabcd",l0,u1)+np.einsum("nmad,nmbc->nabcd",l1,u0)
    d=h[2].transpose(0,3,1,2,4); d=(d-d.swapaxes(1,2))/2
    return d-d.swapaxes(3,4)+prod-prod.swapaxes(3,4)


def go(e,n,na):
    W=-.5j*e/(1+e)
    md=SimpleNamespace(e=e,a=np.sqrt(1-e*e),w=W/2)
    th=(np.arange(na)+.5)*np.pi/na; mu=np.cos(th)
    ab=basis(W,md.a,th); v,d=mesh(n)
    panels=[]; ref={}; worst=np.zeros(2); scale=np.zeros(2)
    end=[1+e,1.2,1.4,1.6,2.,2.5,3.,3.5,4.,5.,10.]
    for a,b in zip(end,end[1:]):
        r=a+(b-a)*(1+v)/2; r[[0,-1]]=a,b
        D=2*d/(b-a)
        dat={float(ri):known(md,ri,mu) for ri in r}
        src=source_panel(md,r,D,th,lambda x:dat[x][0],ab)
        for k,(lam,proj) in enumerate(ab):
            true=np.array([dat[ri][1]@proj for ri in r])
            lhs=operator(e,W,lam,r,D)@true
            worst[k]=max(worst[k],max(abs(lhs-src[:,k])))
            scale[k]=max(scale[k],max(abs(lhs)))
            if b in (1.6,2.,3.):
                z=b-1
                rs=b+2*np.log(z+e)+(1+e)*np.log1p(-2*e/(z+e))/e
                ref[b,k]=(z-e)**2*b*b/(z+e)*np.exp(1j*W*(2*(b+2*np.log(b))-rs))*true[-1]
        panels.append((r,D,src))
    ray=np.exp(2j*np.pi/3)
    lens=[0,5.]
    while lens[-1]*abs(W)<48: lens.append(lens[-1]*2)
    for a,b in zip(lens,lens[1:]):
        r=10+ray*(a+(b-a)*(1+v)/2)
        panels.append((r,2*d/((b-a)*ray),np.zeros((n,2))))
    for k,(lam,_) in enumerate(ab):
        ans,err,_,_=solve_panels(panels,k,W,e,lam,(1.6,2.,3.))
        gold=np.array([ref[r,k] for r in (1.6,2.,3.)])
        yield (e,n,na,2+2*k,worst[k]/scale[k],max(abs(ans-gold))/max(abs(gold)),err)

if __name__=="__main__":
    with (HERE/"manufactured.csv").open("w",newline="") as f:
        out=csv.writer(f); out.writerow("eps radial_nodes polar_nodes L operator_relative screen_relative linear_backerr".split())
        for n,na in ((13,24),(19,36),(23,44)):
            for row in go(.002,n,na): out.writerow(row); print(*row,flush=True)
