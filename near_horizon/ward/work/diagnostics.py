'Independent checks on asymptotic fitting, the tidal control and necessary\n(wt=1) neutral surface-charge conditions. Scripts use no r44 numerical input.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
from spectrum import constants,pole
from fields import data,matrix,coordinates,parents,kerr,hertz
from curvature import einstein,contractions
from kerr_parent_flux import finite_parent

HERE=Path(__file__).resolve().parent


def charge_test(radius,nn):
    nodes,weights=roots_legendre(nn)
    x,u,st=coordinates(radius,nodes)
    _,_,delta,eta,coef=constants()
    metric=kerr(x,u,st,0,eta)
    bg=data(metric,0,0,nn)
    a,b=parents(x,u,st,nn,delta,coef)
    h=tuple(i+0.477885752539053j*j for i,j in zip(a,b))
    S=-einstein(bg,h,tuple(v.conj() for v in h))[3]
    N=data(matrix(lambda i,j:-metric[i][j]),-1,0,nn)
    # Nontrivial manufactured primary with a varying transverse area.
    P=data(matrix(lambda i,j:(1+u*u)/(x+1)*metric[i][j]),-1,0,nn)
    density=4*np.pi*(1+nodes**2)*weights
    vectors=np.array([[1,0,0,0],[0,0,0,1],[1,-radius-1,0,2],[1,radius-1,0,0]])
    gi=np.linalg.inv(bg[0])
    def charges(t):
        return np.einsum("n,na,nab,jb->j",density,gi[:,1],t,vectors).real
    return np.array([charges(t) for t in (S,einstein(bg,N)[1],einstein(bg,P)[1])])


def charge_profiles():
    # A primary P has Phi_H=H0+H1/z, Phi_J=J1/z, Phi_+=0 and
    # Phi_-=2H0+4(H1+J1)/z+C/z^2 from the Noether two-form.
    radii=np.array([2.,3.,5.,8.,13.])
    zinv=1/(radii+1)
    rows=np.array([charge_test(x,36) for x in radii])
    def coeff(val):
        return np.linalg.lstsq(np.column_stack((np.ones(5),zinv)),val,rcond=None)[0]
    src,nj,pp=rows.transpose(1,0,2)
    lam=coeff(src[:,1])[0]/coeff(nj[:,1])[0]
    print("neutral axial mouth and lambda",coeff(src[:,1])[0],lam)
    for name,vals in (("corrected source",src-lam*nj),("primary test",pp)):
        (hc,h1),(jc,j1)=coeff(vals[:,0]),coeff(vals[:,1])
        km=vals[:,3]-2*hc-4*(h1+j1)*zinv
        c=np.dot(zinv**2,km)/np.dot(zinv**2,zinv**2)
        print(name,"H0,H1,J0,J1",hc,h1,jc,j1,"max residual",max(abs(km-c*zinv**2)))


def other_tides():
    nodes,weights=roots_legendre(36)
    _,_,delta,eta,coef=constants()
    for radius in (2.,6.):
        x,u,st=coordinates(radius,nodes)
        metric=kerr(x,u,st,0,eta)
        bg=data(metric,0,0,len(nodes))
        nj=data(matrix(lambda i,j:-metric[i][j]),-1,0,len(nodes))
        a,b=parents(x,u,st,len(nodes),delta,coef)
        h=tuple(i+0.477885752539053j*j for i,j in zip(a,b))
        hb=tuple(t.conj() for t in h)
        flux,term,loc,_=contractions(bg,nodes,weights,radius)
        for ell in (2,3):
            psi=(x*x-1)**2*st*st
            if ell==3:
                psi=psi*x*u
            tide=data(hertz(x,u,st,0,0,psi),0,0,len(nodes))
            ev=einstein(bg,tide,h,hb)
            t3=flux(ev[7])
            z1=term(hb[0],ev[3])
            z2=term(h[0],ev[5])
            ls=loc(tide[0],-ev[6])
            bad=-t3+2*z1.real-ls
            good=-t3+z1+z2-ls
            ej=einstein(bg,tide,nj)
            jterm=-22.9354354927667*(loc(tide[0],ej[2])-flux(ej[3]))
            scale=max(abs(t3),abs(z1),abs(z2),abs(ls))
            print("complex tide",ell,radius,"old",bad,"polarized",good,"fraction",abs(good)/scale,
                  "NJ correction",jterm,"total fraction",abs(good+jterm)/scale)


def finite_limits():
    with (HERE/"kerr_parent_flux.csv").open() as f:
        rows=list(csv.DictReader(f))
    _,_,delta,eta,_=constants()
    for radius in (2.,5.):
        vals=[row for row in rows if row["frequency"]=="fixed" and float(row["radius"])==radius]
        for col in ("fixed_flux_over_eps","exact_clock_over_eps"):
            v=np.array([float(row[col]) for row in vals])
            # Fit a quadratic in eps to each of two consecutive halving triples.
            ext=[(v[k]-6*v[k+1]+8*v[k+2])/3 for k in (-4,-3)]
            print("one-sided extrapolation",radius,col,ext)
        n=36
        node,wt=roots_legendre(n)
        x,u,st=coordinates(radius,node)
        e=float(vals[-1]["eps"])
        raw=(0.5-1j*delta)*(1+e*eta)+2j
        w=np.sqrt(1-e**2)/(1+e)-1j*e/(2*(1+e))*raw
        bg=data(kerr(x,u,st,e,eta),0,0,n)
        bg0=data(kerr(x,u,st,0,eta),0,0,n)
        h=finite_parent(x,u,st,e,eta,raw,w,n,0.09)
        F=contractions(bg0,node,wt,radius)[0]
        test=F(-einstein(bg,h,tuple(v.conj() for v in h))[3]).real/e
        print("offset .09, 36-node endpoint minus .06, 32-node result",
              radius,test-float(vals[-1]["fixed_flux_over_eps"]))


def reference_poles():
    root=(_RELEASE_ROOT / 'spectrum/ladder')/"data"/"zdm_leaver.csv"
    with root.open() as f:
        row=next(r for r in csv.DictReader(f) if float(r["chi"])==0.9999)
    e=float(row["epsilon"])
    _,_,delta,eta,_=constants()
    for n in (0,1):
        pred=(n+0.5-1j*delta)*(1+e*eta)+2j
        _,w,_=pole(e,n,pred,21,int(105/e))
        orig=complex(float(row[f"w{n}_re"]),float(row[f"w{n}_im"]))
        print("absolute difference with archived ladder high-precision pole",n,abs(w-orig))


if __name__=="__main__":
    reference_poles()
    finite_limits()
    charge_profiles()
    other_tides()

