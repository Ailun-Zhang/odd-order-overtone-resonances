"""Necessary surface-charge conditions for a primary particular metric.

For a nonsecular primary P the ADT two-form obeys K_+ Q_V=Q_[K_+,V]
after integration over a sphere. Fit its implied flux profiles using
direct Einstein-source components. Verify the relations on an off-shell
primary P before applying them to the candidate source S0-lambda E(N_J).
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
from fields import coordinates, kerr, data, matrix, parents
from curvature import einstein

HERE = Path(__file__).resolve().parent


def profiles(radius, order):
    nodes, weights = roots_legendre(order)
    x, u, st = coordinates(radius, nodes)
    _, _, delta, eta, coef = constants()
    metric = kerr(x,u,st,0,eta)
    bg = data(metric,0,0,order)
    a,b = parents(x,u,st,order,delta,coef)
    h = tuple(left+0.4778857525390530j*right for left,right in zip(a,b))
    source = -einstein(bg,h,tuple(item.conj() for item in h))[3]
    nj = data(matrix(lambda i,j: -metric[i][j]),-1,0,order)
    # g(d_phi,.) is invariant, as is the scalar exp(-t)/(x+1).
    p = data(matrix(lambda i,j: (1+u*u)*(
        int(i==0)*metric[3][j]+int(j==0)*metric[i][3])+
        (x+1)*(1-u*u)**2*int(i==j==0)+metric[i][j]/(x+1)),-1,0,order)
    vectors = np.array([[1,0,0,0],[0,0,0,1],[1,-(radius+1),0,2],[1,radius-1,0,0]])
    measure = 4*np.pi*(1+nodes**2)*weights
    inv = np.linalg.inv(bg[0])[:,1,:]
    def flux(t):
        return np.einsum('n,na,nab,jb->j',measure,inv,t,vectors).real
    return np.array([flux(t) for t in (source,einstein(bg,nj)[1],einstein(bg,p)[1])])


def fit(radii, vals):
    z = 1/(radii+1)
    basis = np.column_stack([np.ones_like(z),z,z*z])
    coefs = np.linalg.lstsq(basis,vals,rcond=None)[0]
    return coefs, np.max(abs(basis@coefs-vals))


if __name__ == '__main__':
    radii = np.array([2.,3.,5.,7.,12.,20.])
    with (HERE/'charge_profiles.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['nodes','x','tensor','H','phi','Kplus','Kminus'])
        for order in (32,40):
            rows = np.array([profiles(x,order) for x in radii])
            src, nj, pp = (rows[:,k] for k in range(3))
            # Only the mouth angular charge is fixed here. Use independently
            # fitted coefficients, with held-out information in the other currents.
            lam = fit(radii,src)[0][0,1]/fit(radii,nj)[0][0,1]
            for name, val in [('S0',src),('E(NJ)',nj),('E(Ptest)',pp),('corrected',src-lam*nj)]:
                for x, row in zip(radii,val):
                    out.writerow((order,x,name,*row))
                c,fiterr = fit(radii,val)
                print(order,name,'H,phi,K+,K- polynomial coefficients',c.tolist(),
                      'fit max',fiterr,'constant test',c[0,3]-2*c[0,0],
                      '1/z test',c[1,3]-4*(c[1,0]+c[1,1]),flush=True)
            print('lambda from independently fitted axial flux',lam,flush=True)
