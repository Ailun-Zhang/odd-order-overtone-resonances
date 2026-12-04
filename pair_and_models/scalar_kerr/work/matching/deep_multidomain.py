"""Independent multidomain scalar Kerr check, using nu=(omega-m OmegaH)/kappa.

At moderate spins compare to the continued-fraction and ultraspherical
calculations in data/physical_response.csv. At very small epsilon the fitted
residue can be checked without resolving a narrow far zone on a global grid.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
import os
from pathlib import Path
import sys
for env in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[env] = "1"
sys.dont_write_bytecode = True

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sla

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"work"/"solver"))
from kerr_scalar import angular, angular_basis
from leading_cycle import MatchedScalar


def cheb(n):
    p=np.cos(np.pi*np.arange(n+1)/n)
    weights=(-1.)**np.arange(n+1)
    weights[[0,-1]]*=2
    d=(weights[:,None]/weights[None,:])/(p[:,None]-p[None,:]+np.eye(n+1))
    d-=np.diag(d.sum(axis=1))
    return p, d, d@d


class Domain:
    def __init__(self, eps, m, n, ratio=2):
        self.eps, self.m, self.n = eps, m, n
        self.rp, self.rm, self.gap = 1+eps,1-eps,2*eps
        self.spin = np.sqrt((1-eps)*(1+eps))
        self.sync = m*self.spin/(2*self.rp)
        self.kappa = eps/(2*self.rp)
        bounds=[1.]
        while bounds[-1]>eps:
            bounds.append(bounds[-1]/ratio)
        self.bounds=np.r_[0.,bounds[::-1]]
        self.nb=len(self.bounds)-1
        p, d, d2 = cheb(n)
        self.d, self.d2 = d, d2
        self.widths=np.diff(self.bounds)
        self.scale=2/self.widths[:,None]
        self.x=(self.bounds[1:]+self.bounds[:-1])[:,None]/2+p/self.scale
        self.nodes=self.x.flatten()
        self.rows=np.arange(1,self.nb)*(n+1)-n-1
        self.cols=np.arange(1,self.nb)*(n+1)+n
        self.mid=np.argmin(np.abs(self.bounds[1:-1]-eps*2))
        self.pivot=self.rows[self.mid]
        self.interface_col=self.cols[self.mid]
        self.scri=n
        self.sph=angular_basis(m,9)
        self.nus=None
        shape=self.nb*(n+1)
        self.shape=(shape,shape)
        # Global distribution arrays for each dense local block.
        i,j=np.indices((n+1,n+1))
        off=(np.arange(self.nb)*(n+1))[:,None,None]
        self.ridx=np.broadcast_to(i+off,(self.nb,n+1,n+1)).ravel()
        self.cidx=np.broadcast_to(j+off,(self.nb,n+1,n+1)).ravel()

    def pencil(self,nu):
        m, a, g = self.m, self.spin, self.gap
        w=self.sync+self.kappa*nu
        A=angular(m,a*w)[0]
        p0=1-1j*nu
        p2=p0-2*(2j*w-1)
        x=self.x
        b=2j*w*g+(4j*w-2-2j*w*g)*x+p2*x*x
        c=1j*w*g-2j*w+2*w*g*nu+2*a*m*w-a*a*w*w-A + (4j*w-1)*p0*x
        blocks=((1-x)*x*x*self.scale**2)[:,:,None]*self.d2 - (b*self.scale)[:,:,None]*self.d
        blocks[:,np.arange(self.n+1),np.arange(self.n+1)]+=c
        # Local row norm balancing, keeping field RHS weights consistent.
        wts=1/np.maximum(1,np.abs(blocks).max(axis=2))
        blocks *= wts[:,:,None]
        r=self.rows
        blocks[:-1,0,:]=0
        blocks[1:,-1,:]=0
        L=sparse.coo_matrix((blocks.ravel(),(self.ridx,self.cidx)),shape=self.shape).tocsc()
        wts[:-1,0]=0
        wts[1:,-1]=0
        # Replace one continuity relation with the normalization at scri.
        extra_r,extra_c,extra_v=[],[],[]
        for k,(jr,ic) in enumerate(zip(self.rows,self.cols)):
            if jr==self.pivot:
                extra_r.append(jr);extra_c.append(self.scri);extra_v.append(1.)
            else:
                extra_r.extend([jr,jr]);extra_c.extend([jr,ic]);extra_v.extend([1.,-1.])
            lhs=jr+np.arange(self.n+1)
            rhs=ic-self.n+np.arange(self.n+1)
            values=np.r_[self.d[0,:],-self.widths[k]/self.widths[k+1]*self.d[-1,:]]
            extra_r.extend([ic]*(2*(self.n+1)))
            extra_c.extend(np.r_[lhs,rhs]);extra_v.extend(values)
        E=sparse.coo_matrix((extra_v,(extra_r,extra_c)),shape=self.shape).tocsc()
        return sla.splu(L+E),wts.flatten()

    def homogeneous(self,nu):
        A,_=self.pencil(nu)
        unit=np.zeros(self.shape[0],complex)
        unit[self.pivot]=1.
        return A.solve(unit)

    def jump(self,x):
        return x[self.pivot]-x[self.interface_col]

    def center(self,seed):
        cond=lambda nu:self.jump(self.homogeneous(nu))
        # Difference scale resolves the simple zero despite collocation roundoff.
        x=complex(seed)
        for _ in range(9):
            h=2e-5
            dp=(cond(x+h)-cond(x-h))/(2*h)
            dx=cond(x)/dp
            x-=dx
            if abs(dx)<2e-11:
                return x
        return x

    def forced(self,nu,derivative=False):
        mat,weights=self.pencil(nu)
        w=self.sync+self.kappa*nu
        coeff=angular(self.m,self.spin*w)[1]
        o0, o2 = coeff@self.proj0, coeff@self.proj2
        if derivative:
            # Evaluate the exact divided difference at the midpoint. The angular
            # term is applied before the projection onto the target eigenvector.
            mid=(nu+self.nuc)/2
            wm=self.sync+self.kappa*mid
            k, a, g, t = self.kappa,self.spin,self.gap,self.nodes
            db=2j*k*g+(4j*k-2j*k*g)*t+(-1j-4j*k)*t**2
            dc=1j*k*g-2j*k+2*g*(wm+k*mid)+2*a*self.m*k-2*a*a*wm*k
            dc=dc+(4j*k*(1-1j*mid)-1j*(4j*wm-1))*t
            f=(self.nuc-nu)*(o0*(-db*self.particular_dt+dc*self.particular)
                              +o2*(2*a*a*wm*k)*self.particular)
        else:
            f=o0*self.shape0+o2*self.shape2
        solution=mat.solve(weights*f)
        unit=np.zeros(self.shape[0],complex)
        unit[self.pivot]=1.
        mode=mat.solve(unit)
        return -self.jump(solution),self.jump(mode)

    def match_cf(self,nu0,nu1):
        # Only compare overlaps of the two calculations at the same input epsilon.
        # The multidomain root solve itself does not use the continued fraction.
        out={"cf_chi":"","target_abs_omega_minus_cf":"","target_abs_nu_minus_cf":""}
        file=ROOT/"data"/"physical_response.csv"
        if not file.exists():
            return out
        with file.open(encoding="utf-8-sig",newline="") as inp:
            for row in csv.DictReader(inp):
                if int(row["m"])!=self.m or abs(float(row["epsilon"])/self.eps-1)>1e-9:
                    continue
                wc=complex(float(row["omega_n_re"]),float(row["omega_n_im"]))
                delta=self.sync+self.kappa*nu1-wc
                out={"cf_chi":row["a"],"target_abs_omega_minus_cf":abs(delta),
                     "target_abs_nu_minus_cf":abs(delta)/self.kappa}
                break
        return out

    def compute(self):
        calc=MatchedScalar(self.m)
        ref=calc.calculate(np.log(2*self.eps))
        nu0,nu1=(self.center(ref[f"nu{n}"]) for n in (0,1))
        w0=self.sync+self.kappa*nu0
        nuc=self.nuc=2*nu0-nu0.conjugate()
        sph0=angular(self.m,self.spin*w0)[1]@self.sph[2]
        cub_ang=sph0**2*sph0.conj()*self.sph[-1]
        self.proj0=self.sph[2]@cub_ang
        self.proj2=self.sph[2]@(self.sph[3]**2*cub_ang)
        f0=self.homogeneous(nu0)
        cube=3*f0*abs(f0)**2
        self.shape0=cube*(1+self.rm*self.nodes/self.gap)**2
        self.shape2=cube*(self.spin*self.nodes/self.gap)**2
        self.particular=cube*(self.nodes/self.gap)**2/6
        self.particular_dt=((self.particular.reshape(self.nb,-1)@self.d.T)*self.scale).ravel()
        numer,_=self.forced(nu1)
        numerator_derivative,_=self.forced(nu1,derivative=True)
        def derivative(h):
            return (self.jump(self.homogeneous(nu1+h))-self.jump(self.homogeneous(nu1-h)))/(2*h)
        deriv=(4*derivative(.0001)-derivative(.0002))/3
        kr=self.kappa*numer/deriv
        num,den=self.forced(nuc)
        dz=self.kappa*(nuc-nu1)*num/den
        kr_der=self.kappa*numerator_derivative/deriv
        vals={"nu0":nu0,"nu1":nu1,"R":kr,"physical_delta_z":dz,"derivative_frozen_R":kr_der,
              "R_matched":ref["Kres"],"delta_z_matched":ref["physical_delta_z"],
              "derivative_frozen_matched":ref["derivative_frozen_Kres"]}
        nu_match=max(abs(nu0-ref["nu0"]),abs(nu1-ref["nu1"]))
        spin_ref=self.match_cf(nu0,nu1)
        row={"ell_m":self.m,"epsilon":self.eps,"one_minus_chi":self.eps**2/(1+self.spin),
             "phase_mod_2pi":(-2*calc.delta*np.log(2*self.eps))%(2*np.pi),
             "degree_subdomain":self.n,"subdomains":self.nb,"max_abs_nu_minus_leading":nu_match,
             **spin_ref,
             "derivative_matched_rel_error":abs(kr_der-ref["derivative_frozen_Kres"])/abs(ref["derivative_frozen_Kres"]),
             "ratio":self.bounds[3]/self.bounds[2],
             "R_matched_rel_error":abs(kr-ref["Kres"])/abs(ref["Kres"]),
             "physical_matched_rel_error":abs(dz-ref["physical_delta_z"])/abs(ref["physical_delta_z"])}
        for name,val in vals.items():
            row[name+"_re"],row[name+"_im"]=val.real,val.imag
        return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eps",nargs="+",type=float,default=[.01,1e-4,1e-5,1e-6])
    parser.add_argument("--degrees",nargs="+",type=int,default=[22,30])
    parser.add_argument("--m",type=int,default=3)
    parser.add_argument("--ratio",type=float,default=2.)
    parser.add_argument("--output",default="matched_multidomain_l3m3.csv")
    parser.add_argument("--cycle-start",type=float)
    parser.add_argument("--cycles",type=int,default=2)
    parser.add_argument("--phases",type=int,default=12,help="Finite Kerr samples per log-period")
    args=parser.parse_args()
    rows=[]
    epsilons=list(args.eps)
    if args.cycle_start:
        delta=MatchedScalar(args.m).delta
        step=np.pi/(delta*args.phases)
        epsilons.extend(args.cycle_start*np.exp(-step*np.arange(args.phases*args.cycles+1)))
    for e in sorted(set(epsilons),reverse=True):
        for n in args.degrees:
            row=Domain(e,args.m,n,args.ratio).compute()
            print(args.m,e,n,*[row[k] for k in ("R_re","R_im","R_matched_rel_error","physical_matched_rel_error")],flush=True)
            rows.append(row)
    with (ROOT/"data"/args.output).open("w",encoding="utf-8",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()

