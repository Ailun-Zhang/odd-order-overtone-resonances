"""Test the interior particular at fresh nodes and an off-grid radius.
Compute a finite-Kerr quadratic parent source without eliminating its radial
correction. Use the one-connection pole from the MST recurrence and compare
one full outgoing pole. The exact-Kerr Hertz and regular tensor-basis routines
give independent checks of the inner solution.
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
from scipy import linalg,special
from spectrum import constants,pole
from matching_log import smooth
from kerr_parent_flux import finite_parent
from primary_particular import system,evaluate
from curvature import einstein,contractions
from fields import coordinates,kerr,data

HERE = Path(__file__).resolve().parent


def test_particular():
    train = system(2.,48)
    test = system(7.5,39)
    for degree in (26,38,42):
        mat,src,ej = evaluate(train,degree)
        mt,st,jt = evaluate(test,degree)
        augmented = np.column_stack((mat,ej))
        col = np.linalg.norm(augmented,axis=0)
        col[col < 1.e-12] = 1.
        coeff,_,rank,_ = linalg.lstsq(augmented/col,src,cond=2.e-12)
        coeff /= col
        err = np.linalg.norm(mt@coeff[:-1]+jt*coeff[-1]-st)/np.linalg.norm(st)
        print('interior',degree,rank,'lambda',coeff[-1],'heldout norm',err,
              'forcing,exchange,difference',test[-1](coeff),flush=True)


def finite_source(radius, eps, s, w, eta, order=32):
    nodes,weights = special.roots_legendre(order)
    x,u,st = coordinates(radius,nodes)
    bg0 = data(kerr(x,u,st,0,eta),0,0,order)
    bg = data(kerr(x,u,st,eps,eta),0,0,order)
    parent = finite_parent(x,u,st,eps,eta,s,w,order,.045)
    ev = einstein(bg,parent,tuple(t.conj() for t in parent))
    fixed = contractions(bg0,nodes,weights,radius)[0]
    source = -ev[3]
    gi = np.linalg.inv(bg[0])
    meas = np.sqrt(-np.linalg.det(bg[0]))/np.sqrt(1-nodes**2)
    full = (2*np.pi*weights*meas)@np.einsum('na,nab,b->n',gi[:,1],source,
                                            [1.,-radius-1,0.,2.])
    return (fixed(source).real/eps,full.real/eps,np.max(abs(ev[1]))/np.max(abs(parent[0])))


if __name__ == '__main__':
    test_particular()
    _,_,delta,eta,_ = constants()
    with (HERE/'matched_checks.csv').open('w',newline='') as stream:
        out = csv.writer(stream)
        out.writerow(['x','eps','pole','Phi_fixed_over_eps','Phi_full_over_eps','parent_residual'])
        for rad in (2.,5.):
            raw = []
            for eps in (.001,.0005,.00025,.000125):
                s,_ = smooth(eps,0,20,9,delta,eta)
                w = (2*np.sqrt(1-eps*eps)-1j*eps*s)/(2*(1+eps))
                row = finite_source(rad,eps,s,w,eta)
                out.writerow((rad,eps,'one connection',*row))
                raw.append(row[0])
            # Two adjacent quadratic, one-sided extrapolations to eps=0.
            limit = [(8*raw[k+2]-6*raw[k+1]+raw[k])/3 for k in (0,1)]
            print('smooth finite-Kerr quadratic flux/eps',rad,raw,'limits',limit,flush=True)
            eps = .005
            pred = (.5-1j*delta)*(1+eps*eta)+2j
            s,w,_ = pole(eps,0,pred,20,int(85/eps))
            row = finite_source(rad,eps,s,w,eta)
            out.writerow((rad,eps,'two connections',*row))
            print('outgoing QNM',rad,eps,*row,flush=True)
