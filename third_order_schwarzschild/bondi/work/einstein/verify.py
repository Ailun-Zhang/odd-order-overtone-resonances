"""Run finite-radius source checks and write the data used by the report."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from functools import lru_cache
from pathlib import Path
import csv
import math
import numpy as np
import sympy as sp
from curvature import ZERO, einstein, metric_jet
from projections import (U, S, FIELDS, background, angular_jet, ylm, even_metric,
                         odd_metric, master_source, project, quadrature,
                         quadratic_projections, tensor_coefficients)
from radial import OMEGA, radial_coefficients, regular_parent, frobenius_coefficients

DATA=Path(__file__).resolve().parents[2]/"data"
R=sp.symbols("r",positive=True)
TEST_W=0.29-0.12j


@lru_cache(None)
def radial_expr(expr):
    return sp.lambdify(R,[expr,sp.diff(expr,R),sp.diff(expr,R,2)],"numpy",cse=True)


def diff4(fn,r,h):
    sample=[fn(r+j*h) for j in (-2,-1,1,2)]
    return {k:(v0-8*v1+8*v2-v3)/(12*h)
            for k,(v0,v1,v2,v3) in ((k,[v[k] for v in sample]) for k in sample[0])}


def write_csv(name,rows):
    with (DATA/name).open("w",newline="",encoding="utf-8") as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def bianchi(r,l,omega,q,d):
    f=1-2/r; la=l*(l+1); mu=la-2; t=-1j*omega
    # Each identity is normalized by its own largest term if appreciable.
    groups=[[t*q["Qtt"],d["Qtr"],2*(r-1)/(r*r*f)*q["Qtr"],-la/(2*r*r)*q["Qt"]],
            [t*q["Qtr"],d["Qrr"],f*q["Qtt"]/r**2,(2*r-5)/(r*r*f)*q["Qrr"],
             -la*q["Qr"]/(2*r*r),-f*q["Qb"]/r]]
    if l>=1:
        groups.extend(([t*q["Qt"],d["Qr"],2*q["Qr"]/r,q["Qb"],-mu*q["Qsharp"]/(2*r*r)],
                       [t*q["Pt"],d["Pr"],2*q["Pr"]/r,-mu*q["P"]/r**2]))
    err=[(abs(sum(a)),max(map(abs,a))) for a in groups]
    return (max(x for x,_ in err), max((x/y for x,y in err if y>1e-10),default=0))


@lru_cache(None)
def gauge_fields(key):
    """Exact pullback t' = t + a V + b conjugate(V); g'=g0 exactly vacuum."""
    f=1-2/R
    p=R/(1+R)
    y=ylm(2,2)
    der=[(-sp.I*OMEGA*p,y),(sp.diff(p,R),y),(p,sp.diff(y,U)),(2*sp.I*p,y)]
    output=[]
    for i in range(4):
        for j in range(i,4):
            terms=[]
            if key in [(1,0),(0,1)] and i==0:
                c=2 if j==0 else 1
                rt,at=der[j]
                if key==(0,1):
                    rt,at=sp.conjugate(rt),sp.conjugate(at)
                terms.append((-f*c*rt,at))
            if key in [(2,0),(1,1)]:
                ri,ai=der[i]
                rj,aj=der[j]
                if key==(2,0):
                    terms.append((-f*ri*rj,ai*aj))
                else:
                    terms.extend(((-f*ri*sp.conjugate(rj),ai*sp.conjugate(aj)),
                                  (-f*sp.conjugate(ri)*rj,sp.conjugate(ai)*aj)))
            for rt,at in terms:
                output.append((i,j,radial_expr(rt),angular_jet(at)))
    return output


def gauge_test(r,order=10):
    u,_=quadrature(order)
    metric={ZERO:background(r,u)}
    for a,b in ((1,0),(0,1),(2,0),(1,1)):
        terms=[(i,j,rt(r),at(u)) for i,j,rt,at in gauge_fields((a,b))]
        metric[a,b]=metric_jet(u,terms,a*OMEGA-b*OMEGA.conjugate(),2*(a-b))
    full=einstein(metric)
    partial=einstein({k:metric[k] for k in (ZERO,(1,0),(0,1))})
    # Physical local tetrad components remove cos(theta) coordinate effects.
    f=1-2/r; s=1-u*u
    diag=np.sqrt(np.column_stack((np.full_like(u,1/f),np.full_like(u,f),s/r**2,1/(s*r*r))))
    scale=diag[:,:,None]*diag[:,None,:]
    norm=lambda v:np.max(np.abs(scale*v))
    return max(norm(v) for v in full.values()),norm(partial[2,1]),norm(full[2,1])


@lru_cache(None)
def manufactured(l,parity):
    la=l*(l+1); mu=la-2; f=1-2/R; cap=mu+6/R
    if parity=="even":
        rf=[R/(R+1)**2,1/(R+1)**2,1/(R+2),R/(R+3)]
        htt,htr,hrr,r2k=rf
        k=r2k/R**2
        psi=2*R/la*(k+2*f/cap*(f*hrr-R*sp.diff(k,R)))
        n=mu/2
        v=2*f*(n*n*(n+1)*R**3+3*n*n*R**2+9*n*R+9)/(R**3*(n*R+3)**2)
    else:
        rf=[R/(R+1),1/(R+2)]
        ht,hr=rf
        psi=2*R/mu*(sp.diff(ht,R)+sp.I*TEST_W*hr-2*ht/R)
        v=f*(la/R**2-6/R**3)
    wave=(f*sp.diff(f*sp.diff(psi,R),R)+(TEST_W**2-v)*psi)/f
    return [radial_expr(v) for v in rf],sp.lambdify(R,wave,"numpy",cse=True)


def test_master(r,l,m,parity):
    u,w=quadrature(12)
    radial_functions,exact=manufactured(l,parity)
    def source(rr):
        hs=[fun(rr) for fun in radial_functions]
        h=(even_metric if parity=="even" else odd_metric)(u,l,m,TEST_W,hs)
        g=einstein({ZERO:background(rr,u),(1,0):h},(ZERO,(1,0)))
        return project(rr,u,w,g[1,0],l,m)
    q=source(r); dq=diff4(source,r,3e-4*r)
    se,so=master_source(r,l,TEST_W,q,dq)
    return abs((se if parity=="even" else so)/exact(r)-1)


def main():
    checks=[]
    def record(name,r,l,m,value,tolerance):
        value=float(value)
        checks.append(dict(check=name,r=r,l=l,m=m,error=value,tolerance=tolerance,passed=value<tolerance))
        assert value<tolerance,checks[-1]
    for r in [2.5,4.,8.,14.]:
        total,direct,cubic=gauge_test(r)
        record("exact_time_pullback_max_abs_tetrad_G",r,"","",total,2e-10)
        record("exact_time_pullback_cubic_relative_contact",r,2,2,cubic/direct,3e-10)
        for l,m,p in [(2,2,"even"),(4,4,"even"),(3,0,"odd")]:
            record("manufactured_master_relative_"+p,r,l,m,test_master(r,l,m,p),2e-8)
        u,w=quadrature(12); s=1-u*u; f=1-2/r
        diag=np.sqrt(np.column_stack((np.full_like(u,1/f),np.full_like(u,f),s/r**2,1/(s*r*r))))
        g=tensor_coefficients(r,12,50)
        record("physical_linear_Einstein_tetrad_max_abs",r,2,2,
               np.max(abs(diag[:,:,None]*diag[:,None,:]*g[1,0])),2e-11)
        a=quadratic_projections(r,12,50); b=quadratic_projections(r,18,60)
        for key in a:
            err=max(abs(a[key][k]-b[key][k]) for k in FIELDS)
            scale=max(abs(a[key][k]) for k in FIELDS)
            record("quadratic_joint_angle_radial_change",r,*key,err/scale,3e-10)
        y0=regular_parent(2.,50)[0]; x=1-2/r
        rel=np.polynomial.polynomial.polyval(x,frobenius_coefficients(180))*y0/regular_parent(r,50)[0]-1
        record("parent_independent_horizon_Frobenius",r,2,2,abs(rel),1e-10)
    records=[]; master_rows=[]
    qcached=lru_cache(maxsize=10)(lambda r:quadratic_projections(r,12,50))
    # Interior source is in the Schwarzschild chart. No infinity endpoint.
    grid=np.unique(np.round(np.r_[2+np.geomspace(.25,18,49),2.5,3.,4.,6.,8.,10.,14.],10))
    for r in grid:
        at=qcached(r); step=1.5e-4*(r-2)
        for (l,m),q in at.items():
            allq=lambda rr:qcached(rr)[l,m]
            dq=diff4(allq,r,step); omega=2*OMEGA if m else OMEGA-OMEGA.conjugate()
            err,brel=bianchi(r,l,omega,q,dq)
            record("quadratic_Bianchi_relative",r,l,m,brel,3e-7)
            row=dict(r=r,l=l,m=m)
            for key,val in q.items():
                row.update({key+"_re":val.real,key+"_im":val.imag})
            records.append(row)
            if l>=2:
                even,odd=master_source(r,l,omega,q,dq)
                master_rows.append(dict(r=r,l=l,m=m,even_covariant_re=even.real,
                                        even_covariant_im=even.imag,odd_covariant_re=odd.real,
                                        odd_covariant_im=odd.imag))
    write_csv("einstein_quadratic_tensor.csv",records)
    write_csv("einstein_quadratic_master_interior.csv",master_rows)
    record("parent_compact_ODE_max_abs_N50","",2,2,radial_coefficients(50)[1],1e-11)
    write_csv("einstein_validation.csv",checks)
    print("Validation count",len(checks),"quadratic rows",len(records))
    for key in dict.fromkeys(row["check"] for row in checks):
        print(key,max(row["error"] for row in checks if row["check"]==key))


if __name__=="__main__":
    main()

