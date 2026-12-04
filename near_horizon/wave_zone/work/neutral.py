"""Separated, inhomogeneous Kerr solve. Regular ingoing H+ and two continuations
to outgoing infinity across the negative-imaginary-frequency cut. No homogeneous
coefficient is fitted to the claimed result. Run one eps and resolution per call.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse,csv
from functools import lru_cache
from parent import np,Parent,HERE,linalg
from scipy import special
from tensor_source import stress


def mesh(n):
    nodes=-np.cos(np.pi*np.arange(n)/(n-1))
    w=(-1.)**np.arange(n)
    w[[0,-1]]*=.5
    diff=nodes[:,None]-nodes[None,:]
    np.fill_diagonal(diff,1)
    d=(w[None,:]/w[:,None])/diff
    np.fill_diagonal(d,0)
    d-=np.diag(d.sum(axis=1))
    return nodes,d


def basis(W,a,theta,degrees=(2,4)):
    N=len(theta)
    ell=np.arange(2,19)
    j=ell[1:].astype(float)
    v=np.sqrt(j*j-4)/np.sqrt(4*j*j-1)
    x=np.diag(v,1)+np.diag(v,-1)
    c=a*W
    mat=np.diag(ell*(ell+1)-2)-4*c*x-c*c*(x@x)
    val,b=linalg.eig(mat[:-1,:-1])
    S=np.array([np.sqrt((2*l+1)/(4*np.pi)*np.exp(special.gammaln(l-1)-
                   special.gammaln(l+3)))*special.lpmv(2,l,np.cos(theta)) for l in ell[:-1]])
    wt=np.full(N,2./N)
    for j in range(2,N,2):
        wt+=4/(N*(1.-j*j))*np.cos(j*theta)
    result=[]
    for degree in degrees:
        i=np.argmax(abs(b[degree-2]))
        vec=b[:,i]*np.exp(-1j*np.angle(b[degree-2,i]))
        shape=vec@S
        proj=wt*shape/np.sum(wt*shape**2)
        result.append((val[i]+c*c,proj))
    return result


def dtheta(f,parity):
    full=np.concatenate([f,parity*f[:,::-1]],axis=1)
    N=full.shape[1]
    freq=np.fft.fftfreq(N,1/N)
    return np.fft.ifft(1j*freq*np.fft.fft(full,axis=1),axis=1)[:,:N//2]


def source_panel(md,r,Dr,theta,source_at,ab):
    # n = -Delta/(2 Sigma) d_r in ingoing coordinates. Remove Delta zeros
    # before applying either ordered derivative of Teukolsky's T4 operator.
    W=2j*md.w.imag; a=md.a
    nn,nm,mm=np.moveaxis(np.array([source_at(float(ri)) for ri in r]),1,0)
    r=r[:,None]; u=np.cos(theta); s=np.sin(theta)
    sig=r*r+(a*u)**2
    rho=-1/(r-1j*a*u)
    beta=-rho.conj()*u/s/(2*np.sqrt(2))
    pi=1j*a*rho*rho*s/np.sqrt(2)
    tau=-1j*a*s/(np.sqrt(2)*sig)
    alpha=pi-beta.conj()
    mu0=rho/(2*sig)
    def Nop(f):
        return -(Dr@f+2j*W*(1+2/r)*f)/(2*sig)
    def bar(f,par):
        return (dtheta(f,par)-a*W*s*f)/(np.sqrt(2)*(r-1j*a*u))
    A=bar(nm,-1)+(-2*tau.conj()+2*alpha)*nm-Nop(mm)-(2*mu0-mu0.conj())*mm
    B=Nop(nm)+(2*mu0+2*mu0.conj())*nm-bar(nn,1)-(-tau.conj()+2*beta.conj()+2*alpha)*nn
    out=Nop(A)+7*mu0*A+bar(B,-1)+(-tau.conj()+beta.conj()+3*alpha+4*pi)*B
    factor=sig*rho**(-4)*(r-1+md.e)**3/r**2
    return np.stack([(factor*out)@proj for lam,proj in ab],axis=1)


def operator(e,W,lam,r,D):
    a2=1-e*e
    z=r-1
    de=(z-e)*(z+e)
    b=6*z-2j*W*(r*r+a2)
    c=4-10j*W*r-lam
    lp=2/r-3/(z+e)+2j*W*(1+2/r)
    lpp=-2/r**2+3/(z+e)**2-4j*W/r**2
    return de[:,None]*(D@D)+(b+2*de*lp)[:,None]*D+np.diag(c+b*lp+de*(lpp+lp**2))


def solve_panels(panels,which,W,e,lam,queries):
    n=len(panels[0][0]); size=n*len(panels)
    mat=np.zeros((size,size),complex)
    rhs=np.zeros(size,complex)
    for j,(r,D,src) in enumerate(panels):
        a=j*n; b=a+n
        mat[a:b,a:b]=operator(e,W,lam,r,D)
        rhs[a:b]=src[:,which]
        if j:
            left=panels[j-1]
            mat[a-1:a+1]=0; rhs[a-1:a+1]=0
            mat[a-1,a-1]=1; mat[a-1,a]=-1
            mat[a,a-n:a]=left[1][-1]; mat[a,a:b]=-D[0]
    # On the continued contour the unwanted incoming f grows exponentially.
    # Far-end boundary uncertainty is damped on propagation back to positive r.
    mat[-1]=0; mat[-1,-n:]=panels[-1][1][-1]; rhs[-1]=0
    scales=np.max(abs(mat),axis=1)
    f=linalg.solve(mat/scales[:,None],rhs/scales,assume_a="gen",check_finite=False)
    rel=np.max(abs(mat@f-rhs)/(np.abs(mat)@np.abs(f)+np.abs(rhs)+1e-100))
    ans=[]
    for rq in queries:
        p=next(i for i,(r,_,_) in enumerate(panels) if abs(r[-1]-rq)<1e-10)
        # Actual radial coefficient of rho^-4 psi4 at t=0 (BL).
        z=rq-1
        rs=rq+2*np.log(z+e)+(1+e)*np.log1p(-2*e/(z+e))/e
        H=2*(rq+2*np.log(rq))-rs
        radial=(z-e)**2*rq**2/(z+e)*np.exp(1j*W*H)*f[(p+1)*n-1]
        ans.append(radial)
    # Away from the imposed outer boundary, recover the outgoing coefficient
    # of r^3 exp(i W r*) as the constant term. Compare degrees 2 and 4.
    far=np.concatenate([p[0] for p in panels])
    sel=(far.imag!=0)&(abs(W*far)>8)&(abs(W*far)<32)
    if np.count_nonzero(sel)>5:
        t=1/(abs(W)*far[sel])
        d2=np.polynomial.polynomial.polyfit(t,f[sel],2)[0]
        d4=np.polynomial.polynomial.polyfit(t,f[sel],4)[0]
        scri,spread=d4,abs(d4-d2)
    else:
        scri,spread=complex(np.nan),np.nan
    return ans,rel,scri,spread


def run(e,n,na,tag,cut,junction,angle,tail_order,depth,output,degrees=(2,4)):
    md=Parent(e,tag,rm=junction)
    W=2j*md.w.imag
    theta=(np.arange(na)+.5)*np.pi/na
    ab=basis(W,md.a,theta,degrees)
    units=np.cos(theta)
    @lru_cache(None)
    def sample(r):
        return stress(md,r,units)
    t,d=mesh(n)
    def panel(a,b):
        r=a+(b-a)*(1+t)/2
        r[0],r[-1]=a,b
        return r,2*d/(b-a)
    queries=(1.6,2.,3.)
    # Geometric panels resolve the entire near zone down to the true H+.
    points=[1+e]; z=e
    while 2*z < .38:
        z*=2; points.append(1+z)
    points=sorted(set(points+[junction,1.38,*queries,5.,9.,cut]))
    points=[q for j,q in enumerate(points) if not j or q-points[j-1]>2e-9]
    panels=[]
    for a,b in zip(points,points[1:]):
        r,D=panel(a,b)
        # At a one-connection join the two first-order solutions have a
        # derivative mismatch. Differentiate each bulk source on its own side.
        reval=r.copy()
        if b==junction:
            reval[-1]=np.nextafter(b,a)
        panels.append((r,D,source_panel(md,reval,D,theta,sample,ab)))
    # Fit r*source(r) to a far-zone expansion after stripping the outgoing
    # phase. Validate on different real points and vary both overlap and order.
    rr=[]; ss=[]
    for a,b in ((cut,1.5*cut),(1.5*cut,2.5*cut),(2.5*cut,4*cut),(4*cut,7*cut)):
        r,D=panel(a,b)
        s=source_panel(md,r,D,theta,sample,ab)
        rr.extend(r[1:-1]); ss.extend(s[1:-1])
    rr=np.asarray(rr); ss=np.asarray(ss)*rr[:,None]
    train=np.arange(len(rr))%3!=1
    cf=np.polynomial.polynomial.polyfit(cut/rr[train],ss[train],tail_order)
    predicted=np.polynomial.polynomial.polyval(cut/rr[~train],cf).T
    terr=np.max(abs(predicted-ss[~train]),axis=0)/np.max(abs(ss[~train]),axis=0)
    with (HERE/output).open("w",newline="") as file:
        out=csv.writer(file)
        out.writerow("branch eps n na junction cut angle order depth L r re im tail_rel linear_backerr parent_match w_re gamma scri_re scri_im scri_spread".split())
        for sign in (1,-1):
            ray=np.exp(1j*np.deg2rad(sign*angle))
            ext=list(panels)
            radii=[0.,cut*.5]
            while radii[-1]*abs(W)<depth:
                radii.append(2*radii[-1])
            for a,b in zip(radii,radii[1:]):
                r,D=panel(cut+ray*a,cut+ray*b)
                s=np.polynomial.polynomial.polyval(cut/r,cf).T/r[:,None]
                ext.append((r,D,s))
            for k,degree in enumerate(degrees):
                vals,err,scri,spread=solve_panels(ext,k,W,e,ab[k][0],queries)
                for rq,v in zip(queries,vals):
                    out.writerow((tag,e,n,na,junction,cut,sign*angle,tail_order,depth,degree,rq,
                           v.real,v.imag,terr[k],err,abs(md.mismatch),md.w.real,-md.w.imag,
                           scri.real,scri.imag,spread))
                print(tag,e,degree,sign,"r=2",vals[1],"tail",terr[k],"backward",err,flush=True)
    return md,ab,panels,cf

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("e",type=float)
    p.add_argument("output")
    for k,typ,default in (("n",int,14),("na",int,24),("tag",str,"pole"),("cut",float,18.),
        ("junction",float,1.5),("angle",float,120.),("order",int,6),("depth",float,48.)):
        p.add_argument("--"+k,type=typ,default=default)
    a=p.parse_args()
    run(a.e,a.n,a.na,a.tag,a.cut,a.junction,a.angle,a.order,a.depth,a.output)
