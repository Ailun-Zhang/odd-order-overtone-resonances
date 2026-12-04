"Interface jumps for radial's horizon-regular monopole gauge, at real R."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
import sys

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env]="1"
sys.dont_write_bytecode=True

import numpy as np
from numpy.polynomial import polynomial as P
from numpy.polynomial import chebyshev as C
from scipy.linalg import solve
from solve import put, write, horizon_counter_source
from split_source import (WORK, DATA, BILINEAR, compact_source, first_metric,
                          fourier_mode, projections, background, quadrature)
from coupled_metric import DRIVE, NU, OMEGA
from curvature import ZERO, einstein
from phase_source import ring
from radial_fields import channel
from frozen_source import parameters, apply_pencil


def gauge_change(grid,angular):
    y=grid.y
    sig=1-y
    r=grid.r
    u, wt=quadrature(angular)
    bg=background(np.repeat(r,len(u)),np.tile(u,len(r)))
    positive=first_metric(grid,u,1)
    negative=first_metric(grid,u,-1)
    first={ZERO:bg,(1,0):positive,(0,1):negative}
    q=projections(r,u,wt,-einstein(first,BILINEAR)[1,1],0,0)
    rate=-1j*NU
    hrr=-r*q["Qtr"]/(y*rate)
    T=-y*hrr/(2*rate)
    dT=grid.dr(NU,T)
    # L_xi g0, xi^t=T Y00 exp[-i nu(t-h)].  This changes the neutral
    # exterior gauge h_tt=0 into h_tt=f^2 h_rr, regular in ingoing EF.
    metric_fields=[-2*y*rate*T,-y*dT,0*T,0*T]
    jets=[]
    for val in metric_fields:
        dv=grid.dr(NU,val)
        jets.append([val,dv,grid.dr(NU,dv)])
    h=fourier_mode(0,0,NU,np.array(jets),u)
    tensor=-einstein({ZERO:bg,(1,0):positive,(0,1):h},BILINEAR)[1,1]
    raw_force=compact_source(grid,u,wt,tensor)
    # Independent MP master of L_xi h_+, copied from radial horizon_gauge.
    p=channel(4,4)["parent"][:1000]/np.sqrt(6)
    U=P.polyval(y,p)
    Uy=P.polyval(y,P.polyder(p))
    cap=4+3*sig
    K=(sig*(6+3*sig+1.5*sig**2)/cap+1j*OMEGA*(1-2*sig**2))*U+y*sig**2*Uy/2
    F=-1j*OMEGA/np.sqrt(4*np.pi)*(T*U+2*r*y/(3*cap)*(r*K-cap*U)*dT)
    k=parameters()[2]
    ch=-k*sig/y
    D=F-ch
    force=raw_force-horizon_counter_source(sig,k)
    return D,force


class InteriorData:
    def __init__(self,rho,count,angular,terms):
        disk=ring(0.,rho,count)
        field,force=gauge_change(disk,angular)
        self.field=np.fft.fft(field)[:terms]/(count*rho**np.arange(terms))
        self.force=np.fft.fft(force)[:terms]/(count*rho**np.arange(terms))
        self.derivative=P.polyder(self.field)
        self.second=P.polyder(self.derivative)
        # Excluded radial branch: all negative powers of this field/force
        # should be absent after removing the radial horizon subtraction.
        self.negative=max(max(abs(np.fft.fft(v)[-3:]/count*rho**np.array([3,2,1])))
                          for v in (field,force))

    def evaluate(self,sigma):
        y=1-np.asarray(sigma)
        return (P.polyval(y,self.field),-P.polyval(y,self.derivative),
                P.polyval(y,self.second),P.polyval(y,self.force))


def nodal_basis(degree):
    x=-np.cos(np.pi*np.arange(degree+1)/degree)
    v=C.chebvander(x,degree)
    diff=C.chebvander(x,degree-1) @ C.chebder(np.eye(degree+1),axis=0)
    dxx=C.chebvander(x,degree-2) @ C.chebder(np.eye(degree+1),2,axis=0)
    return x,np.linalg.solve(v.T,diff.T).T,np.linalg.solve(v.T,dxx.T).T


def exterior_ray(t,sigma_R,angle):
    a=np.exp(1j*np.deg2rad(angle))
    den=a+(1-a)*t
    return (sigma_R*t/den, sigma_R*a/den**2,-2*sigma_R*a*(1-a)/den**3)


def run(radial, R, degree, angle):
    sigR=2/R
    out=np.array([0,.10,.32,.65,1.])
    inner=np.linspace(sigR,1.,4)
    pieces=[(l,r,False) for l,r in zip(out,out[1:])]+[(l,r,True) for l,r in zip(inner,inner[1:])]
    nx=degree+1
    n=nx*len(pieces)
    matrix=np.zeros((n,n),complex)
    rhs=np.zeros(n,complex)
    x,dx,dxx=nodal_basis(degree)
    identity=np.eye(nx)
    previous=None
    jumps=None
    bulk_error=0.
    exact_inner=np.zeros(n,complex)
    for panel, (left, right, is_inner) in enumerate(pieces):
        idx=panel*nx+np.arange(nx)
        t=(left+right+(right-left)*x)/2
        dt=(2/(right-left))*dx
        dtt=(2/(right-left))**2*dxx
        if is_inner:
            sig=t.astype(complex)
            slope=np.ones(nx)
            curv=np.zeros(nx)
        else:
            sig,slope,curv=exterior_ray(t,sigR,angle)
        ds=dt/slope[:,None]
        dss=(dtt-(curv/slope)[:,None]*dt)/slope[:,None]**2
        matrix[np.ix_(idx,idx)]=apply_pencil(sig[:,None],identity,ds,dss)
        if is_inner:
            D,Ds,Dss,force=radial.evaluate(sig)
            exact_inner[idx]=D
            bulk_error=max(bulk_error,max(abs(force-apply_pencil(sig,D,Ds,Dss))))
            rhs[idx]=force
        if previous is not None:
            prev_idx,prev_d=previous
            l=prev_idx[-1]
            r=idx[0]
            matrix[[l,r]]=0
            matrix[l,l]=1
            matrix[l,r]=-1
            matrix[r,prev_idx]=prev_d
            matrix[r,idx]=-ds[0,:]
            rhs[[l,r]]=0
            if panel==len(out)-1:
                jumps=(l,r)
        previous=idx,ds[-1,:]
    l,r=jumps
    D,Ds,_,_=radial.evaluate(sigR)
    correct=rhs.copy()
    correct[l]=-D
    correct[r]=-Ds
    omit_field=correct.copy()
    omit_field[l]=0
    omit_derivative=correct.copy()
    omit_derivative[r]=0
    solutions=solve(matrix,np.stack([correct,rhs,omit_field,omit_derivative],axis=1))
    row=dict(R_over_M=R,degree=degree,ray_angle_deg=angle,
             max_independent_force_error=bulk_error,
             combined_correct_profile_error=max(abs(solutions[:,0]-exact_inner)),
             regular_negative_laurent_leak=radial.negative)
    put(row,"inner_minus_outer_compact_master",D)
    put(row,"inner_minus_outer_derivative_sigma",Ds)
    for tag,v in zip(("enforce_both","omit_both","omit_value_only","omit_derivative_only"),
                     np.sqrt(6)*solutions[0,:]):
        put(row,"delta_z_"+tag,v)
    return row


def main():
    rows=[]
    for count,ang,rho,term,degree,ray in [(128,10,.68,70,15,58.),
                                          (160,12,.73,84,21,63.),
                                          (192,12,.76,96,27,65.)]:
        data=InteriorData(rho,count,ang,term)
        for R in (3.,4.,5.):
            row=run(data,R,degree,ray)
            row.update(series_radius=rho,series_circle_points=count,series_angular=ang,series_terms=term)
            rows.append(row)
            print(R,degree,row["max_independent_force_error"],row["delta_z_enforce_both_re"],
                  row["delta_z_enforce_both_im"],row["delta_z_omit_both_re"],row["delta_z_omit_both_im"],flush=True)
    write("volume_split_gauge_interface.csv",rows)


if __name__=="__main__":
    main()

