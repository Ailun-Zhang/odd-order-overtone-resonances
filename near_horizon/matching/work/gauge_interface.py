"""Compact second-order gauge in an overlap annulus of finite-spin Kerr.

Project -G2(h,L_xi g) on the reversed finite-spin daughter. The alternate
evaluation differentiates the EH symplectic potential on L_xi h and the
left daughter. At the physical drive include the time component of the
Green identity. No boundary metric or gauge vector is extended to scri.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
from functools import lru_cache

import numpy as np
from scipy import special

from axial_constraint import HERE, TRACKS, ETA, BETA, hertz, radial, data, kerr, coordinates, add, times, reflect, einstein
from fields import matrix


def surface_current(bg, a, b, weights, index):
    gi = np.linalg.inv(bg[0])
    def lower(d):
        return (d.swapaxes(1,2)+d.transpose(0,2,3,1)-d)/2
    conn = np.einsum("nrm,nmij->nrij",gi,lower(bg[1]))
    def variations(field):
        h,d = field
        var = .5*np.einsum("nij,nij->n",gi,h)[:,None,None]*gi-gi@h@gi
        delta = np.einsum("nrm,nmij->nrij",gi,lower(d)-np.einsum("nab,nbij->naij",h,conn))
        return var,delta
    def term(v,c):
        return np.einsum("nij,nij->n",v,c[:,index])-np.einsum("nj,naja->n",v[:,index],c)
    va,ca=variations(a)
    vb,cb=variations(b)
    return weights@(term(va,cb)-term(vb,ca))


class Shell:
    def __init__(self,e,ws,nang):
        self.eps=e
        self.mu,self.wt=special.roots_legendre(nang)
        self.w0,self.w1=ws
        self.kap=e/(2*(1+e))
        self.d=1+e*ETA
        self.sync=np.sqrt(1-e*e)/(1+e)
        self.hs=1j*(np.array(ws)-self.sync)/self.kap
        self.primed=(self.hs+2j*e*ETA)/self.d
        self.dual_mix=None
        self.xlow=1.2/(e**.5*self.d)
        self.width=4/(e**.5*self.d)

    def reversed(self,field,x):
        e,d,k=self.eps,self.d,self.kap
        y=d*x
        logu=np.log1p(-2/(y+1))
        du=2*d/(y*y-1)
        ddu=-4*d*d*y/(y*y-1)**2
        reg=e*(y-1)+2*np.log((y+1)/2)
        dr=d*(e+2/(y+1))
        ddr=-2*d*d/(y+1)**2
        omega=self.sync/2-e*ETA*k
        t,phi=d*(logu+2*k*reg),e*ETA*logu-2*omega*reg
        phase=np.exp(-self.primed[1]*t+2j*phi)
        jac=np.diag([-1.,1.,1.,-1.])
        jac[0,1],jac[3,1]=d*(du+2*k*dr),e*ETA*du-2*omega*dr
        dj=np.zeros((4,4))
        dj[0,1],dj[3,1]=d*(ddu+2*k*ddr),e*ETA*ddu-2*omega*ddr
        h,grad,_=field
        der=jac.T@np.einsum("nlij,lk->nkij",grad,jac)@jac
        der[:,1]+=dj.T@h@jac+jac.T@h@dj
        return phase*(jac.T@h@jac),phase*der

    @lru_cache(None)
    def modes(self,x):
        xyz=coordinates(x,self.mu)
        n=len(self.mu)
        gb=kerr(*xyz,self.eps,ETA)
        bg=data(gb,0,0,n)
        def right(j,w):
            return hertz.finite_parent(*xyz,self.eps,ETA,self.hs[j],w,n,.045)
        a=right(0,self.w0)
        h=add(a,times(BETA,reflect(a)))
        daughter=right(1,self.w1)
        if self.dual_mix is not None:
            ca,cb=self.dual_mix
            daughter=add(times(ca,daughter),times(cb,reflect(daughter)))
        b=self.reversed(daughter,x)
        weights=2*np.pi*self.wt*np.sqrt(-np.linalg.det(bg[0])).real/np.sqrt(1-self.mu**2)
        return xyz[0],gb,bg,h,b,weights

    @lru_cache(None)
    def sample(self,x,channel):
        z,gb,bg,h,b,weights=self.modes(x)
        q = (self.primed[1]-self.primed[0] if channel=="pole" else 2*self.primed[0].real)
        # xi^phi=exp(-q tau) A(x), with compact support on this shell.
        u=(z-self.xlow)/self.width
        square=(4*u*(1-u))**2
        A=square*square
        Ax=A.derivative(0)
        dA=[-q*A,Ax,0,0]
        dg=matrix(lambda i,j:dA[i]*gb[3][j]+dA[j]*gb[3][i])
        gauge=data(dg,-q,0,len(self.mu))
        src=-einstein(bg,gauge,h)[3]
        gi=np.linalg.inv(bg[0])
        density=weights@np.einsum("nab,nab->n",gi@b[0]@gi,src)
        a,dx=A.c[(0,0)],Ax.c.get((0,0),0.)
        grad=np.array([-q*a,dx,0.,0.],dtype=complex)
        dd=np.zeros((4,4),complex)
        dd[0,:]=dd[:,0]=-q*grad
        dd[1,1]=Ax.derivative(0).c.get((0,0),0.)
        def sym(v,m):
            s=v[None,:,None]*m[:,None,:]
            return s+s.swapaxes(-1,-2)
        H,dh=h[:2]
        part=2j*a*H+sym(grad,H[:,3,:])
        der=2j*(grad[None,:,None,None]*H[:,None]+a*dh)
        for j in range(4):
            der[:,j]+=sym(dd[j],H[:,3,:])+sym(grad,dh[:,j,3,:])
        field=part,der
        radial_flux=surface_current(bg,field,b,weights,1)
        dt=self.primed[1]-self.primed[0]-q
        time_term=dt*surface_current(bg,field,b,weights,0)
        return np.array([density,radial_flux,time_term])


def main():
    with ((_RELEASE_ROOT / 'near_horizon/flux')/"data"/"spectrum.csv").open() as f:
        spectra={float(r["epsilon"]):[complex(float(r[f"w{n}_re"]),float(r[f"w{n}_im"])) for n in (0,1)]
                 for r in csv.DictReader(f)}
    original=hertz.radial
    hertz.radial=radial
    try:
        with (HERE/"gauge_interface.csv").open("w",newline="") as f:
            out=csv.writer(f)
            out.writerow("eps channel rcut order side volume flux_difference time_integral error relative_error".split())
            for e in (.01,.001):
                shell=Shell(e,spectra[e],36)
                for channel in ("pole","drive"):
                    for fraction in (.3,.68):
                        cut=shell.xlow+fraction*shell.width
                        rcut=1+e*shell.d*cut
                        for side,a,b in (("inner",shell.xlow,cut),("outer",cut,shell.xlow+shell.width)):
                            flux=shell.sample(b,channel)[1]-shell.sample(a,channel)[1]
                            for order in (8,14):
                                u,wt=special.roots_legendre(order)
                                vals=np.array([shell.sample(a+(1+y)*(b-a)/2,channel) for y in u])
                                vol,_,time=(b-a)/2*(wt@vals)
                                err=abs(vol-flux-time)
                                out.writerow((e,channel,rcut,order,side,vol,flux,time,err,err/abs(flux)))
                                if order==14:
                                    print(e,channel,rcut,side,"flux",flux,"time",time,"relative",err/abs(flux),flush=True)
                shell.sample.cache_clear()
                shell.modes.cache_clear()
    finally:
        hertz.radial=original


if __name__=="__main__":
    main()
