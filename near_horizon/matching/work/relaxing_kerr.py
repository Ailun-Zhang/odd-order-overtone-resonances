'Test a literal Bondi M(u),J(u) substitution on finite advanced Kerr spheres.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
import numpy as np
from scipy import special

from axial_constraint import HERE,ETA,P,smooth,coordinates,kerr,data,einstein,constraint,surface_charges
from fields import matrix


def metric_tangent(e,radius,w,use_retarded,n):
    a,kap=np.sqrt(1-e*e),e/(2*(1+e))
    d=1+e*ETA
    kp=kap*d
    op=a/(2*(1+e))-e*ETA*kap
    z=(radius-1)/(e*d)
    mu,wt=special.roots_legendre(n)
    x,c,s=coordinates(z,mu)
    r=1+e*d*x
    sig=r*r+(a*c)**2
    # Per unit delta M. The axial/energy Bondi ratio is m Re(w)/|w|^2.
    da=2*w.real/abs(w)**2-a
    dt=2*r/sig*(1-2*a*c*c*da/sig)
    off=-s*s*(a*dt+2*r*da/sig)
    pp=s*s*(2*a*da+s*s*(a*a*dt+4*r*a*da/sig))
    ca=matrix(lambda i,j:0.)
    ca[0][0]=dt
    ca[0][3]=ca[3][0]=off
    ca[1][3]=ca[3][1]=-s*s*da
    ca[2][2]=2*a*c*c*da
    ca[3][3]=pp
    pull=np.diag([1/kp,e*d,1.,1.])
    pull[3,0]=op/kp
    sigma=-2*w.imag
    q=sigma/kp
    f=1.
    if use_retarded:
        # Only two radial jets enter the metric, its charge, and E[H].
        rp,rm=1+e,1-e
        star=radius+2*np.log(radius-rm)+np.log((radius-rp)/(radius-rm))/(2*kap)
        delta=(radius-rp)*(radius-rm)
        prime=(radius**2+a*a)/delta
        second=2*radius/delta-prime*2*(radius-1)/delta
        b=2*sigma*e*d*prime
        bb=2*sigma*(e*d)**2*second
        f=np.exp(2*sigma*star)*(1+b*(x-z)+(b*b+bb)*(x-z)**2/2)
    tensor=matrix(lambda i,j:f*sum(pull[k,i]*pull[l,j]*ca[k][l] for k in range(4) for l in range(4)))
    bg=data(kerr(x,c,s,e,ETA),0,0,n)
    H=data(tensor,-q,0,n)
    j,qt=surface_charges(bg,H,wt,mu)
    src=einstein(bg,H)[1]
    fj=constraint(bg,src,wt,mu,q)[0]
    ft=constraint(bg,src,wt,mu,q,0)[0]
    return j,op*j-kp*qt,abs(j-fj),abs(kp*(qt-ft))


def main():
    with (HERE/"axial_exterior.csv").open() as f:
        rows=list(csv.DictReader(f))
    with (HERE/"relaxing_kerr.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow("eps prescription r actual_J_over_ref ansatz_J_over_ref ratio_error_over_eps actual_M_over_refJ ansatz_M_over_refJ J_identity_error M_thermal_identity_error".split())
        for e in (.01,.001,.0001):
            hs,_=smooth(e,0,22,12,-P.imag,ETA)
            w=np.sqrt(1-e*e)/(1+e)-1j*e*hs/(2*(1+e))
            chosen=[r for r in rows if r["branch"]=="smooth" and float(r["eps"])==e and float(r["r"]) in (1.2,2.,4.)]
            assert len(chosen)==3
            ref=float(chosen[0]["J_from_S"])
            for ret in (False,True):
                jk=metric_tangent(e,1.2,w,ret,42)[0]
                for row in chosen:
                    r=float(row["r"])
                    j,m,err,em=metric_tangent(e,r,w,ret,42)
                    act=float(row["J_from_S"])/ref
                    out.writerow((e,"u" if ret else "v",r,act,j/jk,(act-j/jk)/e,
                                  float(row["M_from_S"])/ref,m/jk,err,em))
                    if ret and r==2:
                        print("u-cut radial spin ratio",e,act,j/jk,"difference/eps",(act-j/jk)/e,err,em)


if __name__=="__main__":
    main()
