'Regular highest-weight metric particular solutions of the lower Einstein equations.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
from functools import lru_cache
from radial import WORK, Rung
import numpy as np
from scipy import special, linalg
from fields import Jet, coordinates, kerr, correction, matrix, data, parents
from curvature import einstein
from spectrum import constants

_,_,DELTA,ETA,COEF = constants()
P = .5-1j*DELTA
BETA = .477885752539053j
PAIR = np.triu_indices(4)


def add(*terms):
    return tuple(sum(x[i] for x in terms) for i in range(3))


def times(a, h):
    return tuple(a*x for x in h)


def conj(h):
    return tuple(x.conj() for x in h)


class Grid:
    def __init__(self,radius,count):
        self.radius,self.count = radius,count
        self.mu,self.wt = special.roots_legendre(count)
        x,u,st = self.coord = coordinates(radius,self.mu)
        self.g = kerr(x,u,st,0,ETA)
        self.bg = data(self.g,0,0,count)
        self.gamma = data(correction(x,u,st,ETA),0,0,count)
        a,b = parents(x,u,st,count,DELTA,COEF)
        self.h = add(a,times(BETA,b))
        self.hb = conj(self.h)
        self.nj = data(matrix(lambda i,j:-self.g[i][j]),-1,0,count)
        z = radius+1
        frame = np.zeros((count,4,4))
        frame[:,0,0],frame[:,1,0],frame[:,1,1] = z,1,1/z
        frame[:,2,2],frame[:,3,0],frame[:,3,3] = 1,-2*np.sqrt(1-self.mu**2),np.sqrt(1-self.mu**2)
        self.inv = np.linalg.inv(frame)

    def norm_rows(self,t):
        return ((self.inv.swapaxes(1,2)@t@self.inv)[:,PAIR[0],PAIR[1]]*np.sqrt(self.wt[:,None])).ravel()

    def basis(self,m,w):
        x,u,st = self.coord
        z = x+1
        forms = [[z,0,0,0],[1,1/z,0,0],
                 [-2j*st,0,1,1j*st],[2j*st,0,1,-1j*st]]
        spin = [0,0,1,-1]
        terms = []
        for i,j in zip(*PAIR):
            q = spin[i]+spin[j]
            # Tensor harmonics are smooth in Cartesian frames at both poles.
            if m >= abs(q):
                angular = st**(m-abs(q)) * ((1+u)**q if q>=0 else (1-u)**(-q))
            else:
                angular = st**abs(q)   # m=0, |q|=1,2
            factor = (z/2)**(1j*m-w)*angular
            terms.append(matrix(lambda a,b:factor*(forms[i][a]*forms[j][b]+
                                      (forms[j][a]*forms[i][b] if i!=j else 0))))
        return terms

    def field(self,m,w,coeff,nj=0.):
        _,u,_ = self.coord
        du = Jet({k:v for k,v in u.c.items() if k!=(0,0)})
        val,der = np.polynomial.chebyshev.chebval,np.polynomial.chebyshev.chebder
        out = matrix(lambda i,j:Jet.value(0))
        for term,c in zip(self.basis(m,w),coeff):
            f = Jet.value(val(self.mu,c))+du*val(self.mu,der(c))+(du*du/2)*val(self.mu,der(c,2))
            out = matrix(lambda i,j:out[i][j]+f*term[i][j])
        result = data(out,-w-1j*m,1j*m,self.count)
        if nj:
            result = add(result,times(nj,self.nj))
        return result

    def design(self,m,w,degree,with_nj):
        _,u,_ = self.coord
        mu = self.mu
        base = np.eye(degree+1)
        val,der = np.polynomial.chebyshev.chebval,np.polynomial.chebyshev.chebder
        v,dv,ddv = (val(mu,der(base,i,axis=0)).T for i in (0,1,2))
        blocks = []
        for term in self.basis(m,w):
            vals = []
            for f in (1,u,u*u/2):
                h = data(matrix(lambda i,j:f*term[i][j]),-w-1j*m,1j*m,self.count)
                vals.append(self.norm_rows(einstein(self.bg,h)[1]).reshape(-1,10))
            a = vals[0]
            b = vals[1]-mu[:,None]*a
            c = vals[2]-mu[:,None]*b-mu[:,None]**2*a/2
            block = a[:,:,None]*v[:,None]+b[:,:,None]*dv[:,None]+c[:,:,None]*ddv[:,None]
            blocks.append(block.reshape(-1,degree+1))
        if with_nj:
            blocks.append(self.norm_rows(einstein(self.bg,self.nj)[1])[:,None])
        return np.column_stack(blocks)

    def fit(self,src,m,w,degree,with_nj=False):
        mat = self.design(m,w,degree,with_nj)
        col = np.linalg.norm(mat,axis=0)
        col[col<1e-11] = 1
        vec = self.norm_rows(src)
        coeff,_,rank,_ = linalg.lstsq(mat/col,vec,cond=3e-12)
        coeff /= col
        nj = coeff[-1] if with_nj else 0.
        cs = coeff[:10*(degree+1)].reshape(10,-1)
        return cs,nj,np.linalg.norm(mat@coeff-vec)/np.linalg.norm(vec)

    def source2(self):
        return -.5*einstein(self.bg,self.h,self.h)[3],-einstein(self.bg,self.h,self.hb)[3]

    def source3(self,h4,h0):
        direct = -.5*einstein(self.bg,self.h,self.h,self.hb)[7]
        charged = -einstein(self.bg,self.hb,h4)[3]
        neutral = -einstein(self.bg,self.h,h0)[3]
        return direct,charged,neutral


def solve(degree,train,tests):
    s4,s0 = train.source2()
    c4,j4,e4 = train.fit(s4,4,2*P,degree)
    c0,j0,e0 = train.fit(s0,0,1,degree,with_nj=True)
    h4 = train.field(4,2*P,c4)
    h0 = train.field(0,1,c0,j0)
    src = sum(train.source3(h4,h0))
    c3,j3,e3 = train.fit(src,2,P+1,degree)
    result = []
    for grid in tests:
        h4 = grid.field(4,2*P,c4)
        h0 = grid.field(0,1,c0,j0)
        h3 = grid.field(2,P+1,c3)
        s4,s0 = grid.source2()
        cubic = grid.source3(h4,h0)
        s3 = sum(cubic)
        errors = []
        for h,src in zip((h4,h0,h3),(s4,s0,s3)):
            rows = grid.norm_rows
            errors.append(np.linalg.norm(rows(einstein(grid.bg,h)[1]-src))/np.linalg.norm(rows(src)))
        result.append((degree,grid.radius,grid.count,j0,e4,e0,e3,*errors,
                       *(np.linalg.norm(grid.norm_rows(t)) for t in cubic)))
    return result,(c4,c0,c3,j0)


def run():
    train = Grid(2.5,53)
    tests = [Grid(4.,48),Grid(9.,54)]
    with (WORK/"gravity_particular.csv").open("w",newline="") as stream:
        out = csv.writer(stream)
        out.writerow("degree x nodes lambda_NJ train4 train0 train3 heldout4 heldout0 heldout3 norm_direct norm_m4 norm_m0_including_NJ".split())
        for deg in (22,32,42):
            rows,coeff = solve(deg,train,tests)
            out.writerows(rows)
            print(*rows,sep="\n",flush=True)
            stream.flush()
        np.savez(WORK/"gravity_primary_metrics.npz",c4=coeff[0],c0=coeff[1],c3=coeff[2],nj=coeff[3])


if __name__ == "__main__":
    run()
