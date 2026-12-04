"""Independent inhomogeneous Leaver-series check of the nonlinear transfer.

Horizon Taylor coefficients are regular. A minimal Nollert tail selects the
analytic continuation of the outgoing solution at scri. No Chebyshev radial
derivatives, collocation, or transformed Chebyshev-space sources are reused.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from pathlib import Path
import csv

import numpy as np
from scipy.linalg import lapack
from kerr_scalar import Solver, angular, horizon, radial_coefficients


def recurrence(a,m,w,A,N):
    j=np.arange(N+1,dtype=float)
    b0,b1,b2,c0,c1=radial_coefficients(a,m,w,A)
    upper=(j+1)*(j+b0)
    diag=-2*j*(j-1)+b1*j+c0
    lower=(j-1)*(j-2+b2)+c1
    rp,_,d=horizon(a)
    tail=1-np.sqrt(-2j*w*d/N)+(-.75-2j*w*rp)/N
    return upper,diag,lower,tail


class ForcedLeaver:
    def __init__(self,s,N):
        self.s,self.N=s,N
        w=s.poles[0]
        A=angular(s.m,s.a*w)[0]
        up,b,lo,tail=recurrence(s.a,s.m,w,A,N)
        ratios=np.zeros(N+1,complex)
        ratios[N]=tail
        for j in range(N,0,-1):
            ratios[j-1]=-lo[j]/(b[j]+up[j]*ratios[j])
        u=np.r_[1.,np.cumprod(ratios[:-1])]
        u/=np.sum(u)
        self.u_horizon=u[0]
        self.u_tail=u[-1]
        product=3*np.convolve(np.convolve(u,u)[:N+1],u.conj())[:N+1]
        rp,rm,d=horizon(s.a)
        rr=np.array([rp,-rm])/d
        aa=s.a*np.array([1.,-1.])/d
        self.q0=np.convolve(product,np.convolve(rr,rr))[:N+1]
        self.q2=np.convolve(product,np.convolve(aa,aa))[:N+1]

    def z(self,w):
        s,N=self.s,self.N
        A,vec=angular(s.m,s.a*w)
        rhs=(vec@s.proj0)*self.q0+(vec@s.proj2)*self.q2
        up,b,lo,tail=recurrence(s.a,s.m,w,A,N)
        b[-1]+=up[-1]*tail
        _,_,_,values,info=lapack.zgtsv(lo[1:],b,up[:-1],rhs,
                        overwrite_b=True,overwrite_d=True,overwrite_dl=True,overwrite_du=True)
        if info:
            raise ArithmeticError(info)
        return np.sum(values)


def residue(s,pole):
    radius=.035*abs(pole.imag)
    steps=radius*np.exp(2j*np.pi*np.arange(16)/16)
    return np.mean([d*s.z(pole+d) for d in steps])


def main():
    rows=[]
    for m in [2,3]:
        for a in [0.,.5,.7,.9,.99,.999]:
            eps=horizon(a)[2]/2
            spectral=Solver(a,int(np.ceil(95/np.sqrt(eps))),m)
            w=spectral.poles[1]
            r=residue(spectral,w)
            z=spectral.z(spectral.omega_c)
            for factor in [30,140]:
                depth=max(480 if factor==30 else 850,int(np.ceil(factor/eps)))
                f=ForcedLeaver(spectral,depth)
                fr=residue(f,w)
                fz=f.z(spectral.omega_c)
                rows.append(dict(m=m,chi=a,eps=eps,degree=spectral.N,depth=depth,
                    Leaver_z_re=fz.real,Leaver_z_im=fz.imag,spectral_z_re=z.real,spectral_z_im=z.imag,
                    rel_z_diff=abs(fz-z)/abs(z),Leaver_res_re=fr.real,Leaver_res_im=fr.imag,
                    spectral_res_re=r.real,spectral_res_im=r.imag,rel_res_diff=abs(fr-r)/abs(r),
                    abs_horizon_fundamental_diff=abs(f.u_horizon-spectral.u0[-1]),abs_parent_Taylor_tail=abs(f.u_tail)))
    file=Path(__file__).resolve().parents[2]/'data'/'solver_forced_leaver.csv'
    with file.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows[1::2]:
        print(row['m'],row['chi'],row['rel_z_diff'],row['rel_res_diff'])


if __name__=='__main__':
    main()


