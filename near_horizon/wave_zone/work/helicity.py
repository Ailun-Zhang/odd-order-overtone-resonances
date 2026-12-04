"""Measure the IRG mixture from the unwanted radiative Weyl polarization.
The complex reflected covariant metric and its derivatives are transformed
before the two curvature contractions. No input mixing coefficient in the fit.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from parent import Parent,HERE,np,constants
from scipy import special
from fields import coordinates,data,kerr
from kerr_parent_flux import finite_parent
from manufactured import linear_riemann

def reflect(h):
    signs=np.array([1,1,-1,1])
    ans=[]
    for t in h:
        a=t[::-1]
        for k in range(1,t.ndim):
            shape=[1]*a.ndim; shape[k]=4
            a=a*signs.reshape(shape)
        ans.append(a)
    return ans

def solve(md,x,eta,npts):
    e,a,w=md.e,md.a,md.w
    d=1+e*eta; kp=md.k*d; op=a/(2*(1+e))-e*eta*md.k
    u,wt=special.roots_legendre(npts);s=np.sqrt(1-u*u); zero=0*u
    xyz=coordinates(x,u)
    bg=data(kerr(*xyz,e,eta),0,0,npts)
    h=finite_parent(*xyz,e,eta,md.h,w,npts,.045)
    r=1+e*d*x;sig=r*r+(a*u)**2
    # Common Delta/(eps*d) of each ingoing vector cancels in the ratios.
    nv=np.array([zero,-.5/sig,zero,zero]).T
    mb=np.array([-1j*kp*a*s,zero,1+zero,-1j*(1/s-op*a*s)]).T/(np.sqrt(2)*(r-1j*a*u[:,None]))
    def helicities(h):
        riem=linear_riemann(bg,h)
        return [np.einsum("na,nb,nc,nd,nabcd->n",nv,m,nv,m,riem) for m in (mb,mb.conj())]
    a0,ap=helicities(h);b0,bp=helicities(reflect(h))
    beta=-np.vdot(bp,wt*ap)/np.vdot(bp,wt*bp)
    norm=lambda v:np.sqrt(wt@np.abs(v)**2)
    return beta,norm(ap+beta*bp)/norm(a0+beta*b0),norm(ap+.477885752539053j*bp)/norm(a0+.477885752539053j*b0)

if __name__=="__main__":
    eta=constants()[3]
    with (HERE/"helicity.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow("eps x angles beta_re beta_im fitted_leakage quoted_leakage".split())
        for e in (.01,.001,.0001,.00001):
            md=Parent(e,"pole")
            for x,n in ((2.,26),(6.,36)):
                b,fit,quoted=solve(md,x,eta,n)
                out.writerow((e,x,n,b.real,b.imag,fit,quoted))
                print(e,x,b,fit,quoted)
