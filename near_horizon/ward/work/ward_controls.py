"""Complex tidal controls, a genuinely off-shell control, and a primary test.
Einstein derivatives are complex-multilinear. The off-shell prediction is
the mixed derivative of sqrt(-g) g^(-1) times the linear Einstein residual.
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
from curvature import einstein, contractions
from fields import coordinates, kerr, data, matrix, hertz, parents, correction
from spectrum import constants

HERE = Path(__file__).resolve().parent


def controls(radius, order, writer):
    u,w = roots_legendre(order)
    x,v,sn = coordinates(radius,u)
    _,_,delta,eta,coef = constants()
    metric = kerr(x,v,sn,0,eta)
    bg = data(metric,0,0,order)
    gd = data(correction(x,v,sn,eta),0,0,order)
    inv = np.linalg.inv(bg[0])
    a,b = parents(x,v,sn,order,delta,coef)
    h = tuple(left+0.4778857525390530j*right for left,right in zip(a,b))
    hb = tuple(item.conj() for item in h)
    hmix,bmix = inv@h[0],inv@hb[0]
    def trace(mat):
        return np.trace(mat,axis1=1,axis2=2)[:,None,None]
    density2 = (hmix@bmix+bmix@hmix
                -(trace(hmix)*bmix+trace(bmix)*hmix)/2)@inv
    density2 += (trace(hmix)*trace(bmix)/4-trace(hmix@bmix)/2)*inv
    flux,term,loc,_ = contractions(bg,u,w,radius)
    dK = np.array([1.,-(radius+1),0.,2.])
    measure = 4*np.pi*w*(1+u*u)
    pp = data(matrix(lambda i,j:metric[i][j]/(x+1)),-1,0,order)
    et = einstein(bg,gd,pp)
    print('TB primary conformal tensor',radius,order,flux(et[3]),loc(gd[0],et[2]))
    nj = data(matrix(lambda i,j:-metric[i][j]),-1,0,order)
    lam = -576.43036520767/(8*np.pi)
    for kind in ('l2','l3','off-shell'):
        if kind == 'off-shell':
            tensor = matrix(lambda i,j:metric[i][j]*(1+x*x*v*v)/(1+x))
        else:
            extra = x*v if kind=='l3' else 1
            tensor = hertz(x,v,sn,0,0,(x*x-1)**2*sn**2*extra)
        gamma = data(tensor,0,0,order)
        e = einstein(bg,gamma,h,hb)
        triple = flux(e[7])
        first,second = term(hb[0],e[3]),term(h[0],e[5])
        local = loc(gamma[0],-e[6])
        xi = -triple+first+second-local
        predicted = np.einsum('n,na,nab,b->',measure,density2[:,1],e[1],dK)
        ej = einstein(bg,gamma,nj)
        jterm = lam*(loc(gamma[0],ej[2])-flux(ej[3]))
        incorrect = -triple+2*first.real-local+jterm
        row = (radius,order,kind,incorrect,xi,jterm,xi+jterm,predicted,
               abs(xi-predicted)/max(1,abs(triple),abs(first)+abs(second),abs(local)))
        writer.writerow(row)
        print(*row,sep='  ',flush=True)


if __name__ == '__main__':
    with (HERE/'ward_controls.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['x','order','gamma','r44_formula','bulk_correct','J_correction',
                         'full_correct','bulk_offshell_prediction','relative_Ward_error'])
        for n in (32,40):
            for rad in (2.,6.):
                controls(rad,n,writer)
