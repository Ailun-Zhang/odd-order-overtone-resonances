"""Actual sphere integrals, including a complex tidal control, in binary64.
Run with -B. The separate arbitrarily normalized mixture tests interference.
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
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre
from spectrum import constants
from fields import coordinates,kerr,correction,data,matrix,hertz,parents
from curvature import einstein,contractions

HERE=Path(__file__).resolve().parent


def add(a,b,factor):
    return tuple(q+factor*r for q,r in zip(a,b))


def check(radius, order, writer):
    u, weights=roots_legendre(order)
    x,uj,st=coordinates(radius,u)
    _,_,delta,eta,coef=constants()
    bgm=kerr(x,uj,st,0,eta)
    bmat=matrix(lambda i,j: (1+uj*uj)*(i==j==0))
    gmat=correction(x,uj,st,eta)
    bg=data(bgm,0,0,order)
    gamma=data(gmat,0,0,order)
    c=data(bmat,-1,0,order)
    nj=data(matrix(lambda i,j:-bgm[i][j]),-1,0,order)
    # Coefficient of exp(-t) in L_{K_-} gamma.
    def slope(i,j):
        dg=[-1,-(x-1),0,0]
        return ((x-1)*gmat[i][j].derivative(0)
                +int(i==0)*sum(dg[k]*gmat[k][j] for k in range(4))
                +int(j==0)*sum(dg[k]*gmat[i][k] for k in range(4))
                +int(i==1)*gmat[1][j]+int(j==1)*gmat[i][1])
    sl=data(matrix(slope),-1,0,order)
    a,b=parents(x,uj,st,order,delta,coef)
    h=add(a,b,0.4778857525390530j)
    k=np.array([1.,-(radius+1),0.,2.])
    dk=np.zeros((4,4)); dk[0]=k; dk[1,1]=-1
    flux,term,loc,axial=contractions(bg,u,weights,radius)
    def primary(v):
        lie=np.einsum("c,ncab->nab",k,v[1])+dk@v[0]+v[0]@dk.T
        return np.max(np.abs(lie))/np.max(np.abs(v[0]))
    def row(kind,name,*vals):
        writer.writerow((order,radius,kind,name,*vals))
    cross=einstein(bg,gamma,c)
    ej=einstein(bg,gamma,nj)
    slope_e=einstein(bg,gamma,sl)
    row("background","clock_NJ_slope",flux(cross[3]).real,axial(ej[2]).real,
        (loc(gamma[0],ej[2])-flux(ej[3])).real,flux(slope_e[3]).real)
    fundweight=0.5+1j*(2-delta)
    # A regular, deliberately off-shell correction with the parent's weight.
    # I1 only uses the known weight and the leading on-shell primary.
    u1=data(matrix(lambda i,j:(1+uj*uj)**2*(1-uj*uj)*(1+x) *
                   ((i==j==0)+1j*(i==j==1))),-fundweight,2j,order)
    # The axial Killing covector is a K_+ invariant; e^-t dt is invariant too.
    pp=data(matrix(lambda i,j:(1+uj*uj)*((i==0)*bgm[3][j]+(j==0)*bgm[3][i])),-1,0,order)
    e1=einstein(bg,tuple(z.conj() for z in a),u1)
    lhs,rhs=flux(e1[3]),term(a[0].conj(),e1[2])
    e2=einstein(bg,gamma,pp)
    ltb,rtb=flux(e2[3]),loc(gamma[0],e2[2])
    row("ward","I1_L_R_TB_L_R",lhs,rhs,ltb,rtb)
    for name,par in (("A",a),("Bbar",b),("mix",h)):
        hb=tuple(z.conj() for z in par)
        e=einstein(bg,gamma,par,hb)
        source=-e[6]
        t3=flux(e[7]); aa=term(hb[0],e[3]); ab=term(par[0],e[5])
        ls=loc(gamma[0],source)
        xi=-t3+aa+ab-ls
        denom=max(abs(t3),abs(aa+ab),abs(ls))
        row("Kerr",name,t3.real,(aa+ab).real,ls.real,xi.real,abs(xi)/denom,
            axial(source).real,flux(source).real,primary(par),np.max(abs(e[2]))/np.max(abs(par[0])))
        if name=="mix" and radius==2:
            # Independently build the l=2, m=0 complex IRG vacuum tidal metric.
            tidal=data(hertz(x,uj,st,0,0,(x*x-1)**2*st**2),0,0,order)
            et=einstein(bg,tidal,par,hb)
            tt3=flux(et[7]); ta=term(hb[0],et[3]); tb=term(par[0],et[5]); tls=loc(tidal[0],-et[6])
            tj=einstein(bg,tidal,nj)
            jdiff=loc(tidal[0],tj[2])-flux(tj[3])
            bad=-tt3+2*ta.real-tls
            good=-tt3+ta+tb-tls
            row("tidal","complex_l2",tt3,ta,tb,tls,bad,good,jdiff)
        print(order,radius,name,f"triple={t3.real:.12g} sum_A={aa.real+ab.real:.12g} Loc={ls.real:.12g} Xi={xi:.3g} rel={abs(xi)/denom:.2g}",flush=True)


if __name__=="__main__":
    with (HERE/"fluxes.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        for nn in (24,36,48):
            for radius in (2.,5.,20.):
                check(radius,nn,writer)
                stream.flush()

