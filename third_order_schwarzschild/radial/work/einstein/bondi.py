"""Bondi strain completion from lower-order data and the linear MP metric master.

Radial Laurent coefficients are manipulated on a complex circle in x=1/r.
The circle only evaluates truncated asymptotic series; no QNM is analytically
continued through a branch cut. Angles are u=cos(theta) and phi=0.
"""
from functools import lru_cache
from pathlib import Path
import csv
import sys
import numpy as np
from numpy.polynomial import polynomial as poly
from projections import OMEGA,sphere,quadrature
from radial import reconstruction


class LaurentSphere:
    def __init__(self,rho=.012,ns=40,nu=14,parent_degree=12,second_degree=5):
        self.parent_degree=parent_degree;self.second_degree=second_degree
        self.rho=rho
        self.n=ns; self.u,self.w=quadrature(nu)
        self.s=1-self.u**2
        self.x=rho*np.exp(2j*np.pi*np.arange(ns)/ns)
        self.r=1/self.x
        self.f=1-2*self.x
        self.k=np.fft.fftfreq(ns)*ns
        # Differentiate polynomial after multiplying by (1-u^2)^3.
        v=np.polynomial.legendre.legvander(self.u,nu-1)
        coef=np.polynomial.legendre.legder(np.eye(nu),axis=0)
        vd=np.polynomial.legendre.legvander(self.u,nu-2)@coef
        basic=np.linalg.solve(v.T,vd.T).T
        weight=self.s**3
        self.da=(basic*weight[None,:])/weight[:,None]+np.diag(6*self.u/self.s)
        self.omega=np.zeros((nu,2,2))
        self.omega[:,0,0]=1/self.s
        self.omega[:,1,1]=self.s
        self.inv_omega=np.linalg.inv(self.omega)

    def broadcast(self,values,ndim):
        return np.asarray(values).reshape((self.n,)+(1,)*(ndim-1))

    def coeff(self,field,k=0):
        return np.fft.fft(field,axis=0)[k%self.n]/(self.n*self.rho**k)

    def dr(self,field):
        coeff=np.fft.fft(field,axis=0)
        return -self.broadcast(self.x,field.ndim)*np.fft.ifft(self.broadcast(self.k,field.ndim)*coeff,axis=0)

    def primitive(self,field):
        """Antiderivative in r at fixed u_Bondi. Its constant coefficient is zero."""
        coeff=np.roll(np.fft.fft(field,axis=0),-1,axis=0)
        coeff[0]=0
        div=self.k.copy(); div[0]=1
        return np.fft.ifft(-coeff/self.broadcast(div*self.rho,field.ndim),axis=0)

    def deriv(self,field,rate,m):
        return np.stack((rate*field,self.dr(field),np.einsum("ab,nb...->na...",self.da,field),
                         1j*m*field),axis=2)

    def lie(self,vector,vrate,vm,field,frate,fm):
        df=self.deriv(field,frate,fm)
        dv=self.deriv(vector,vrate,vm)
        conn=np.einsum("nxim,nxma->nxia",dv,field)
        return np.einsum("nxc,nxcij->nxij",vector,df)+conn+conn.swapaxes(2,3)

    def g0(self):
        shape=(self.n,len(self.u),4,4)
        g=np.zeros(shape,complex)
        g[:,:,0,0]=-self.f[:,None]; g[:,:,0,1]=g[:,:,1,0]=-1
        g[:,:,2:,2:]=self.r[:,None,None,None]**2*self.omega
        return g

    def to_bondi(self,field,rate,m,trace_target=0):
        """Choose xi from rr, rA and determinant, fixed sphere and retarded time.

        For the second-order scalar, trace_target equals [Tr(h1_AB^2)]/(2r^2).
        """
        r=self.r[:,None]; f=self.f[:,None]
        g0=self.g0()
        def gradient(z):
            da=self.deriv(z,rate,m)[:,:,2:]
            return np.einsum("xab,nxb->nxa",self.inv_omega,da)
        u=self.primitive(-field[:,:,1,1]/2)
        def build(U,V0=0):
            v=self.primitive((np.einsum("xab,nxb->nxa",self.inv_omega,field[:,:,1,2:])+gradient(U))/(r[:,:,None]**2))+V0
            # In u=cos(theta) coordinates sqrt(det Omega)=1.
            dv=self.deriv(v,rate,m)
            div=dv[:,:,2,0]+dv[:,:,3,1]
            tr=np.einsum("xab,nxab->nx",self.inv_omega,field[:,:,2:,2:])
            R=(tr-trace_target-2*r*r*div)/(4*r)
            return np.concatenate((U[:,:,None],R[:,:,None],v),axis=2)
        xi=build(u)
        test=field-self.lie(xi,rate,m,g0,0,0)
        # Residual angular shift fixes the order r^2 coefficient of g_{uA}.
        V0=np.einsum("xab,xb->xa",self.inv_omega,self.coeff(test[:,:,0,2:],-2))/rate
        xi=build(u,V0)
        test=field-self.lie(xi,rate,m,g0,0,0)
        # A constant in xi^u changes the r^0 coefficient of g_{ur} by rate*U0.
        u=u-self.coeff(test[:,:,0,1])/rate
        xi=build(u,V0)
        shifted=field-self.lie(xi,rate,m,g0,0,0)
        return xi,shifted

    def quantities(self,z,l,m):
        """Extract the ordinary RW-basis fields in outgoing Bondi coordinates."""
        hs=sphere(l,m)(self.u)
        y=hs[0]
        w=2*np.pi*self.w
        def project(a):
            return np.einsum("nx,x->n",a,w)
        r=self.r
        Yvec=np.stack(np.broadcast_arrays(hs[1],hs[2]),axis=1)
        Yvec=np.einsum("xab,xb->xa",self.inv_omega,Yvec)
        def tensor(which):
            t=np.empty((len(w),2,2),complex)
            t[:,0,0],t[:,0,1],t[:,1,0],t[:,1,1]=hs[which],hs[which+1],hs[which+1],hs[which+2]
            return self.inv_omega@t@self.inv_omega
        tr=np.einsum("xab,nxab->nx",self.inv_omega,z[:,:,2:,2:])
        lam=l*(l+1); mu=lam-2
        K=project(tr*np.conj(y))/(2*r*r)
        j=[project(np.einsum("nxa,xa->nx",z[:,:,a,2:],Yvec.conj()))/lam for a in (0,1)]
        G=2*project(np.einsum("nxab,xab->nx",z[:,:,2:,2:],tensor(5).conj()))/(lam*mu*r*r)
        h=[project(z[:,:,i,jj]*np.conj(y)) for i,jj in [(0,0),(0,1),(1,1)]]
        return h,j,K,G

    def master(self,field,rate,l,m):
        r=self.r; f=self.f; lam=l*(l+1); cap=lam-2+6/r
        h,j,K,G=self.quantities(field,l,m)
        along=h[0]-2*f*h[1]+f*f*h[2]
        dk=-rate*K+f*self.dr(K)
        return r*G+2*r/lam*(K+2*(along-r*dk)/cap-2*lam*(-j[0]+f*j[1])/(r*cap))

    def projected_tensor_product(self,A,B,l,m):
        aa=np.einsum("xac,nxcd,xdb->nxab",self.inv_omega,A,self.inv_omega)
        prod=np.einsum("nxab,nxab->nx",aa,B)
        y=sphere(l,m)(self.u)[0]
        return np.einsum("nx,x->n",prod,2*np.pi*self.w*np.conjugate(y))


def outgoing_parent(space,mirror=False,degree=12):
    """Return first-order retarded radial series P=exp(-i omega r_*)Psi."""
    w=-OMEGA.conjugate() if mirror else OMEGA; rate=-1j*w
    x=poly.Polynomial([0,1]); f=1-2*x; n=2
    den=(n+3*x)**2
    vnum=2*f*x**2*(n*n*(n+1)+3*n*n*x+9*n*x*x+9*x**3)
    def dstar(a):
        return -x*x*f*a.deriv()
    def residual(a):
        return den*(dstar(dstar(a))-2*rate*dstar(a))-vnum*a
    coeff=[1/np.sqrt(6)]
    for k in range(1,degree+1):
        a=residual(poly.Polynomial(coeff))
        coeff.append(-a.coef[k+1]/(den.coef[0]*2*rate*k))
    return poly.polyval(space.x,coeff),poly.polyval(space.x,poly.polyder(coeff))*(-space.x**2)


def first(space,mirror=False):
    m=-2 if mirror else 2; w=-OMEGA.conjugate() if mirror else OMEGA; rate=-1j*w
    f=space.f; r=space.r
    p,pr=outgoing_parent(space,mirror,space.parent_degree)
    raw=reconstruction()(r,w,p,pr-rate*p/f)
    h0,h1,h2,r2k=raw[::3]
    y=sphere(2,m)(space.u)[0]
    h=np.zeros_like(space.g0())
    h[:,:,0,0]=h0[:,None]*y
    h[:,:,0,1]=h[:,:,1,0]=(h1+h0/f)[:,None]*y
    h[:,:,1,1]=(h2+2*h1/f+h0/f**2)[:,None]*y
    h[:,:,2:,2:]=r2k[:,None,None,None]*y[:,None,None]*space.omega
    xi,b=space.to_bondi(h,rate,m)
    return p,h,xi,b


def quadratic_gauge_test(space):
    rate=-1j*OMEGA
    p,h,xi,b=first(space)
    # -L_xi h1 + (1/2) L_xi^2 g0.
    # Equivalent form uses the already calculated linear Bondi metric.
    j=-0.5*space.lie(xi,rate,2,h+b,rate,2)
    master_j=space.master(j,2*rate,4,4)
    # Load independent regulated-master solution and its return to raw MP.
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"quadratic"))
    from radial_fields import channel
    d=channel(4,4)
    a,c=d['p']
    raw_counter=(a*space.r+c*space.r**2)*p*p
    shift=master_j-raw_counter
    b44=sum(d['average'])/6+space.coeff(shift)
    c1=space.coeff(b[:,:,2:,2:],-1)
    prod=space.projected_tensor_product(c1[None,:,:,:],c1[None,:,:,:],4,4)[0]
    d44=((rate*rate)/(2*rate)-2*rate)*prod/(20*18)
    qbondi=(b44+d44)*np.sqrt(20*18)/2
    return qbondi,space.coeff(shift,-2),space.coeff(shift,-1),d44,space.coeff(shift),c1

def rate(key):
    a,b=key
    return -1j*(a*OMEGA-b*OMEGA.conjugate())


def emm(key):
    return 2*(key[0]-key[1])


K1=((1,0),(0,1))
K2=((2,0),(1,1))
KC=(2,1)


def key_lies(space,xis,fields):
    out={}
    for ki,xi in xis.items():
        for kj,h in fields.items():
            k=(ki[0]+kj[0],ki[1]+kj[1])
            if k[0]>2 or k[1]>1:
                continue
            term=space.lie(xi,rate(ki),emm(ki),h,rate(kj),emm(kj))
            out[k]=out.get(k,0)+term
    return out


def tensor_sources(space,metric,orders,projected):
    """Einstein in outgoing coordinates, then raise/project in Schwarzschild."""
    from curvature import einstein
    from projections import project
    n=space.n; u=space.u
    jets={}
    for k,h in metric.items():
        d=space.deriv(h,rate(k),emm(k)); dd=space.deriv(d,rate(k),emm(k))
        jets[k]=tuple(v.reshape((-1,)+v.shape[2:]) for v in (h,d,dd))
    g=einstein(jets,orders)
    result={}
    for k,l,m in projected:
        s=-g[k].reshape((n,len(u),4,4))
        f=space.f[:,None]
        st=s.copy()
        st[:,:,1,1]=s[:,:,1,1]-2*s[:,:,0,1]/f+s[:,:,0,0]/f**2
        st[:,:,0,1]=st[:,:,1,0]=s[:,:,0,1]-s[:,:,0,0]/f
        st[:,:,1,2:]=st[:,:,2:,1]=s[:,:,1,2:]-s[:,:,0,2:]/f[:,:,None]
        vals=[project(r,u,space.w,row,l,m) for r,row in zip(space.r,st)]
        result[l,m]={f:np.array([v[f] for v in vals]) for f in vals[0]}
    return result


def covariant_source(space,l,k,q):
    """Return the even and odd (Box_2−V) sources with the retarded phase removed."""
    from projections import master_source
    rate_k=rate(k)
    dq={name:space.dr(v)-rate_k*v/space.f for name,v in q.items()}
    return master_source(space.r,l,1j*rate_k,q,dq)


def scri_quadratic_solution(space,l,m,p,pother,q):
    """Solve the formal inhomogeneous raw MP asymptotic recurrence.

    The homogeneous outgoing constant comes independently from the converged
    quadratic regulated master; a polynomial counterterm converts its constant
    to the raw MP convention. Powers through x**5 suffice for the cubic shift.
    """
    folder=Path(__file__).resolve().parent.parent/"quadratic"
    if str(folder) not in sys.path:
        sys.path.insert(0,str(folder))
    from radial_fields import channel
    k=(2,0) if m else (1,1)
    lam=l*(l+1); n=(lam-2)/2; r=space.r; x=space.x; f=space.f
    w=rate(k)
    if l%2:
        pot=f*(lam*x*x-6*x**3)
    else:
        pot=2*f*x*x*(n*n*(n+1)+3*n*n*x+9*n*x*x+9*x**3)/(n+3*x)**2
    rhs=f*covariant_source(space,l,k,q)[l%2]
    def wave(v):
        star=f*space.dr(v)
        return f*space.dr(star)-2*w*star-pot*v
    folder=Path(__file__).resolve().parents[2]/"data"
    with (folder/"quadratic_convergence.csv").open() as fh:
        rows=[row for row in csv.DictReader(fh) if int(row['l'])==l and int(row['m'])==m]
    row=max(rows,key=lambda row:int(row['N']))
    regulated=complex(float(row['master_re']),float(row['master_im']))/6
    cfg=channel(l,m); a,b=cfg['p']
    const=regulated-space.coeff((a*r+b*r*r)*p*pother)
    series=np.zeros_like(x)
    for j in range(-2,space.second_degree+1):
        if j==0:
            series+=const
        else:
            coeff=space.coeff(rhs-wave(series),j+1)/(2*w*j)
            series+=coeff*x**j
    return series


def second_fields(space,parents):
    """Return raw order-two metrics in outgoing coordinates with RW/low gauges."""
    from curvature import ORDERS
    from projections import sphere
    r=space.r; f=space.f
    mode=[(k,l,emm(k)) for k in K2 for l in (range(5) if k==(1,1) else (4,))]
    qq=tensor_sources(space,{(0,0):space.g0(),**{k:parents[k][1] for k in K1}},
                      ORDERS[:-1],mode)
    h2={k:np.zeros_like(space.g0()) for k in K2}
    for k,l,m in mode:
        q=qq[l,m]; y,yu,yp,xu,xp,*_=sphere(l,m)(space.u)
        y=np.broadcast_to(y,space.u.shape)
        w=rate(k)
        wder=lambda v:space.dr(v)-w*v/f
        if l>=2:
            p=parents[1,0][0]
            other=parents[0,1][0] if k==(1,1) else p
            psi=scri_quadratic_solution(space,l,m,p,other,q)
            lam=l*(l+1); mu=lam-2; n=mu/2; cap=mu+6/r
        if l%2==0:
            if l==0:
                htt=np.zeros_like(r); r2k=htt.copy()
                hrr=-r*q['Qtr']/(f*w)
                htr=r*(q['Qrr']+f*f*hrr/r**2)/(2*w*f)
            else:
                A=(n*(n+1)*r*r+3*n*r+6)/(r*r*(n*r+3))
                K=f*wder(psi)+A*psi-4*r*r*f*f*q['Qtt']/(lam*cap)
                hrr=r*wder(K)/f+cap*(lam*psi/(2*r)-K)/(2*f*f)
                htr=w*(r*K-cap*psi/2)/f-2*r*r*q['Qtr']/lam
                htt=f*(q['Qsharp']+f*hrr)
                r2k=r*r*K
            h2[k][:,:,0,0]+=htt[:,None]*y
            for i,j in [(0,1),(1,0)]:
                h2[k][:,:,i,j]+=(htr+htt/f)[:,None]*y
            h2[k][:,:,1,1]+=(hrr+2*htr/f+htt/f**2)[:,None]*y
            h2[k][:,:,2:,2:]+=r2k[:,None,None,None]*y[:,None,None]*space.omega
        else:
            if l==1:
                ht=np.zeros_like(r);hr=q['Pr']/w**2
            else:
                curl=mu*psi/(2*r)
                ht=f*r*r/mu*(wder(curl)+2*curl/r-q['Pt'])
                hr=r*r/(f*mu)*(q['Pr']+w*curl)
            for a,vec in enumerate((xu,xp),2):
                h2[k][:,:,0,a]+=ht[:,None]*vec
                h2[k][:,:,a,0]+=ht[:,None]*vec
                h2[k][:,:,1,a]+=(hr+ht/f)[:,None]*vec
                h2[k][:,:,a,1]+=(hr+ht/f)[:,None]*vec
    return h2


def cubic_asymptotics(space,check_sources=False,return_metric=False):
    from curvature import ORDERS
    p={k:first(space,mirror=k==(0,1)) for k in K1}
    h1={k:v[1] for k,v in p.items()}
    xi1={k:v[2] for k,v in p.items()}
    b1={k:v[3] for k,v in p.items()}
    h2=second_fields(space,p)
    p2=key_lies(space,xi1,{k:-(h1[k]+b1[k])/2 for k in K1})
    xi2={};b2={}
    for k in K2:
        tr=0
        for i in K1:
            j=(k[0]-i[0],k[1]-i[1])
            if j in b1:
                a=b1[i][:,:,2:,2:]; b=b1[j][:,:,2:,2:]
                tr+=np.einsum("xab,nxbc,xcd,nxda->nx",space.inv_omega,a,space.inv_omega,b)
        tr/=2*space.r[:,None]**2
        xi2[k],b2[k]=space.to_bondi(h2[k]+p2[k],rate(k),emm(k),tr)
    # e^{-eps² L2} e^{-eps L1}, through order eps³. L3 g0 has zero MP master.
    ll=key_lies(space,xi1,{k:(2*h1[k]+b1[k])/6 for k in K1})
    j3=-key_lies(space,xi1,h2)[KC]+key_lies(space,xi1,ll)[KC]-key_lies(space,xi2,b1)[KC]
    shift=space.master(j3,rate(KC),2,2)
    # Cubic shear/news contact using both real-metric orderings.
    c2total=0; n2total=0; second_shears={}
    for k,field in b2.items():
        for ell in ((4,) if k==(2,0) else (2,3,4)):
            hs=sphere(ell,emm(k))(space.u); col=8 if ell%2 else 5
            y=np.empty_like(space.omega,dtype=complex)
            y[:,0,0],y[:,0,1],y[:,1,0],y[:,1,1]=hs[col],hs[col+1],hs[col+1],hs[col+2]
            C=space.coeff(field[:,:,2:,2:],-1)
            factor=ell*(ell+1)*(ell-1)*(ell+2)/2
            contraction=np.einsum("xab,xbc,xcd,xda->x",space.inv_omega,C,space.inv_omega,y.conj())
            cf=np.sum(2*np.pi*space.w*contraction)/factor
            second_shears[ell,emm(k)]=np.sqrt(2*factor)/2*cf*(-1j if ell%2 else 1)
    for k,field in b1.items():
        j=(2-k[0],1-k[1])
        c1=space.coeff(field[:,:,2:,2:],-1); c2=space.coeff(b2[j][:,:,2:,2:],-1)
        prod=2*space.projected_tensor_product(c1[None],c2[None],2,2)[0]
        c2total+=prod
        n2total+=rate(k)*rate(j)*prod
    contact=(n2total/rate(KC)-rate(KC)*c2total)/24
    result=dict(shift=shift,contact=contact,quadratic_shears=second_shears)
    if check_sources:
        channel=[(KC,2,2)]
        raw=tensor_sources(space,{(0,0):space.g0(),**h1,**h2},ORDERS,channel)
        bg=tensor_sources(space,{(0,0):space.g0(),**b1,**b2},ORDERS,channel)
        sr=space.f*covariant_source(space,2,KC,raw[2,2])[0]
        sb=space.f*covariant_source(space,2,KC,bg[2,2])[0]
        x=space.x; n=2; f=space.f
        v=2*f*x*x*(n*n*(n+1)+3*n*n*x+9*n*x*x+9*x**3)/(n+3*x)**2
        st=f*space.dr(shift)
        lhs=f*space.dr(st)-2*rate(KC)*st-v*shift
        result.update(raw=sr,bondi=sb,difference=sr+lhs-sb)
        if return_metric:
            result.update(h1=h1,h2=h2,b1=b1,b2=b2,j3=j3,raw_q=raw[2,2])
    return result

