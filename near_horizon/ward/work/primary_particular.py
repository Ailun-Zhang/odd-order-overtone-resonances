"""Solve for a local weight-one primary particular neutral metric.
All ten amplitudes are represented by regular axisymmetric angular tensors.
Fit E(P) at one radius, withholding a different radius and different angles.
Gauge-null directions are discarded by SVD. This is an interior test only.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
from pathlib import Path
import csv
import numpy as np
from scipy import linalg,special
from fields import Jet,coordinates,kerr,correction,matrix,data,parents
from curvature import einstein,contractions
from spectrum import constants

HERE=Path(__file__).resolve().parent


def system(radius,order):
    nv,weights=special.roots_legendre(order)
    x,u,st=coordinates(radius,nv)
    z=x+1
    _,_,delta,eta,coef=constants()
    g=kerr(x,u,st,0,eta)
    bg=data(g,0,0,order)
    a,b=parents(x,u,st,order,delta,coef)
    h=tuple(i+0.477885752539053j*j for i,j in zip(a,b))
    src=-einstein(bg,h,tuple(t.conj() for t in h))[3].real
    n=data(matrix(lambda i,j:-g[i][j]),-1,0,order)
    ej=einstein(bg,n)[1].real
    # Fit the scale coefficient along with P. Its independent axial charge
    # estimate is used only for comparison after the fit.
    forms=[[z,0,0,0],[1,1/z,0,0],[0,0,1,0],[-2*st,0,0,st]]
    frame=np.zeros((order,4,4))
    frame[:,0,0]=radius+1
    frame[:,1,0]=1
    frame[:,1,1]=1/(radius+1)
    frame[:,2,2]=1
    frame[:,3,0]=-2*np.sqrt(1-nv*nv)
    frame[:,3,3]=np.sqrt(1-nv*nv)
    inv=np.linalg.inv(frame)
    ij=np.triu_indices(4)
    def normalized(t):
        return (radius+1)*(inv.swapaxes(1,2) @ t.real @ inv)[:,ij[0],ij[1]]
    # Each coefficient multiplies e^-t/z. Axis smoothness makes the polar
    # angular block isotropic at u=+-1; spin-1 and spin-2 parts vanish there.
    def basis(i,j,kind):
        def component(k,l):
            val=forms[i][k]*forms[j][l]
            if i!=j:
                val+=forms[j][k]*forms[i][l]
            if kind=="round":
                val+=forms[3][k]*forms[3][l]
            elif kind=="vector":
                val*=st
            elif kind=="anisotropic":
                val*=st*st
            return val/z
        return matrix(component)
    ansatz=[basis(i,j,kind) for i,j,kind in (
        (0,0,"base"),(0,1,"base"),(1,1,"base"),(0,2,"vector"),(0,3,"vector"),
        (1,2,"vector"),(1,3,"vector"),(2,2,"round"),(2,2,"anisotropic"),(2,3,"anisotropic"))]
    abc=[]
    for t in ansatz:
        pieces=[]
        for f in (1,u,u*u/2):
            field=data(matrix(lambda i,j:f*t[i][j]),-1,0,order)
            pieces.append(normalized(einstein(bg,field)[1]))
        A=pieces[0];B=pieces[1]-nv[:,None]*A
        C=pieces[2]-nv[:,None]*B-nv[:,None]**2*A/2
        abc.append((A,B,C))
    def projected_equation(coefficients):
        pmat=matrix(lambda i,j:Jet.value(0))
        du=Jet({key:val for key,val in u.c.items() if key!=(0,0)})
        for t,coeffs in zip(ansatz,np.reshape(coefficients[:-1],(10,-1))):
            poly=np.polynomial.chebyshev
            f=(Jet.value(poly.chebval(nv,coeffs))+du*poly.chebval(nv,poly.chebder(coeffs))+
               du*du*poly.chebval(nv,poly.chebder(coeffs,2))/2)
            pmat=matrix(lambda i,j:pmat[i][j]+f*t[i][j])
        rest=tuple(a+coefficients[-1]*b for a,b in zip(data(pmat,-1,0,order),n))
        gamma=data(correction(x,u,st,eta),0,0,order)
        flux,term,_,_=contractions(bg,nv,weights,radius)
        hb=tuple(q.conj() for q in h)
        geom=einstein(bg,gamma,h,hb)
        force=-flux(geom[7])+term(hb[0],geom[3])+term(h[0],geom[5])
        exchange=flux(einstein(bg,gamma,rest)[3])
        return force.real,exchange.real,(force-exchange).real
    return nv,weights,abc,normalized(src),normalized(ej),projected_equation


def evaluate(system_data, degree):
    u,weights,abc,target,ej,_=system_data
    n=len(u)
    base=np.eye(degree+1)
    pol=np.polynomial.chebyshev
    v=pol.chebval(u,base).T
    dv=pol.chebval(u,pol.chebder(base,axis=0)).T
    ddv=pol.chebval(u,pol.chebder(base,2,axis=0)).T
    blocks=[A[:,:,None]*v[:,None,:]+B[:,:,None]*dv[:,None,:]+C[:,:,None]*ddv[:,None,:]
            for A,B,C in abc]
    mat=np.concatenate(blocks,axis=2)
    # Quadrature norm of frame components.
    def flatten(t):
        return (t*np.sqrt(weights).reshape((n,)+(1,)*(t.ndim-1))).reshape((10*n,)+t.shape[2:])
    return flatten(mat),flatten(target),flatten(ej)


if __name__=="__main__":
    train=system(2.,46)
    test=system(5.,43)
    with (HERE/"primary_particular.csv").open("w",newline="") as stream:
        out=csv.writer(stream)
        out.writerow("degree fitted_lambda axial_lambda rank n_columns train_relative heldout_relative heldout_no_NJ S1_at_5 G2_rest_at_5 difference_at_5".split())
        for degree in (8,14,20,26,32,38,42):
            mat,src,ej=evaluate(train,degree)
            mtest,stest,jtest=evaluate(test,degree)
            augmented=np.column_stack((mat,ej))
            scales=np.linalg.norm(augmented,axis=0)
            scales[scales<1e-12]=1
            coeff,_,rank,_=linalg.lstsq(augmented/scales,src,cond=2e-12)
            coeff/=scales
            fitted=coeff[-1]
            err=np.linalg.norm(augmented@coeff-src)/np.linalg.norm(src)
            outside=np.linalg.norm(mtest@coeff[:-1]+fitted*jtest-stest)/np.linalg.norm(stest)
            raw,_,_,_=linalg.lstsq(mat/scales[:-1],src,cond=2e-12)
            noc=np.linalg.norm(mtest@(raw/scales[:-1])-stest)/np.linalg.norm(stest)
            proj=test[-1](coeff)
            out.writerow((degree,fitted,-22.9354354927667,rank,len(coeff),err,outside,noc,*proj))
            print(degree,"rank",rank,"lambda",fitted,"fit",err,"holdout",outside,
                  "without NJ",noc,"S1 - exchange",proj,flush=True)

