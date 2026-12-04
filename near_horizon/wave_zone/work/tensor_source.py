"""Effective Einstein stress of a unit-strain parent. Compute the three
Kinnersley projections divided by their horizon zeros before differentiating.
The ORG Hertz map is written in advanced coordinates with Delta factors
cancelled algebraically. Numerical arrays are vectorized in polar angle.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from parent import np, Parent, HERE, Jet
from fields import coordinates, harmonic, matrix, data
from curvature import einstein


def tetrad_data(md,rval,mu):
    e,a,w=md.e,md.a,md.w
    q=min(1.,rval-1)
    # Constant, local change of basis. Derivatives use the SAME constants.
    om=a/(rval*rval+a*a)
    x,u,s=coordinates(0.,mu)
    r=rval+q*x
    z=(rval-1)+q*x
    de=(z-e)*(z+e)
    sig=r*r+(a*u)**2
    gap=(r-rval)*(r+rval)
    ell=[(1-a*om*s*s)/q,0,0,-a*s*s]
    az=[om*gap/q,0,0,r*r+a*a]
    bg=matrix(lambda i,j:de/sig*ell[i]*ell[j]-q*(ell[i]*(j==1)+ell[j]*(i==1))
          -s*s/sig*az[i]*az[j]-sig*(i==j==2))
    # Barred NP world for the positive-frequency single H-minus parent.
    rho=-1/(r+1j*a*u)
    rhob=rho.conjugate()
    beta=-rhob*u/s/(2*np.sqrt(2.))
    pi=-1j*a*rho*rho*s/np.sqrt(2.)
    tau=1j*a*s/sig/np.sqrt(2.)
    bb=beta.conjugate()
    alpha=pi-bb
    mu0=rho/(2*sig)
    mu0b=rhob/(2*sig)
    den=np.sqrt(2.)*(r+1j*a*u)
    def db(f):
        return (f.derivative(1)+(a*w*s-2/s)*f)/den
    def dn(f):
        return -f.derivative(0)/(2*q*sig)
    psi=md.yjet(rval,q)*harmonic(u,md.ang)
    p1=db(psi)+(-4*alpha+pi)*psi
    p2=dn(psi)-3*mu0*psi
    hnn=db(p1)+(-3*alpha-bb+5*pi)*p1
    hmm=dn(p2)+(2*mu0+mu0b)*p2
    hnm=db(p2)+(-3*alpha+bb+5*pi+tau.conjugate())*p2+dn(p1)+(2*mu0-2*mu0b)*p1
    n=[v/(2*sig) for v in ell]
    mb=[-1j*s*om*gap/(den*q),0,-sig/den,-1j*(r*r+a*a)*s/den]
    tensor=matrix(lambda i,j:rho**(-4)*(n[i]*n[j]*hnn+mb[i]*mb[j]*hmm-
                        (n[i]*mb[j]+mb[i]*n[j])*hnm/2))
    h=data(tensor,-1j*(w-2*om)/q,2j,len(mu))
    bg=data(bg,0.,0.,len(mu))
    # Ordinary (unbarred world) n/Delta and mbar, upper index.
    sig0=rval*rval+(a*mu)**2
    st=np.sqrt(1-mu*mu)
    zeros=np.zeros_like(mu)
    n0=np.array([zeros,-.5/(q*sig0),zeros,zeros]).T
    mb0=np.array([-1j*q*a*st,zeros,1+zeros,-1j*(1/st-om*a*st)]).T
    mb0/=np.sqrt(2)*(rval-1j*a*mu[:,None])
    return bg,h,n0,mb0


def stress(md,r,mu,diagnostic=False):
    bg,h,n,mb=tetrad_data(md,r,mu)
    tensors=einstein(bg,h,tuple(t.conj() for t in h))
    # Input to the radial operator is +Sigma rho^-4 T4[G2].
    # Einstein source is -G2/(8 pi), radial Teukolsky source is -8 pi Sigma rho^-4 T4[T].
    g2=tensors[3]
    def contract(a,b):
        return np.einsum("na,nab,nb->n",a,g2,b)
    triple=np.array([contract(n,n),contract(n,mb),contract(mb,mb)])
    if not diagnostic:
        return triple
    # Physical large-radius strain multiplied by r on the T slice, removing
    # only the unit outgoing phase (tetrad contractions use a bilinear form).
    strain=r*np.einsum("na,nab,nb->n",mb,h[0],mb)
    mirror=r*np.einsum("na,nab,nb->n",mb.conj(),h[0],mb.conj())
    sc=harmonic(coordinates(0,mu)[1],md.ang).c[0,0]
    return triple,np.max(abs(tensors[1]))/np.max(abs(h[0])),strain,mirror,sc


if __name__=="__main__":
    import csv,time
    with (HERE/"parent_checks.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow("branch eps r w_real w_im mismatch scaled_linear_residual strain_norm_ratio opposite_ratio".split())
        for tag in ("smooth","pole"):
            for e in (.01,.001,.0001):
                t0=time.monotonic()
                md=Parent(e,tag)
                for r in (1+e*1.01,1.3,1.8,3.,16.,1000.):
                    m=np.cos((np.arange(20)+.5)*np.pi/20)
                    tr,lin,ha,hb,sc=stress(md,r,m,True)
                    row=(tag,e,r,md.w.real,md.w.imag,abs(md.mismatch),lin,
                              np.linalg.norm(ha)/np.linalg.norm(sc),np.linalg.norm(hb)/np.linalg.norm(sc))
                    out.writerow(row)
                print(tag,e,"match",md.mismatch,"last",row[-3:],"seconds",time.monotonic()-t0,flush=True)
