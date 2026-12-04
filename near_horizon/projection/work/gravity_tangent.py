"""Solve the first variations of both binary metrics in a finite throat slab.

The free null directions of the least-squares problem are fixed by its scaled
minimum-norm solution. This choice supplies a local particular, not the Kerr
exterior boundary data. The diagnostic residual tests all ten Einstein equations.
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
import sys
from gravity_particular import Grid, P, ETA, BETA, WORK, conj, times, add, PAIR
from fields import Jet, data, matrix, kerr
from curvature import einstein
from kerr_parent_flux import finite_parent
import numpy as np
from scipy import linalg


def reflect(h):
    parity = np.array([1,1,-1,1])
    result = []
    for tensor in h:
        a = tensor[::-1]
        for i in range(1,a.ndim):
            shape = [1]*a.ndim
            shape[i] = 4
            a = a*parity.reshape(shape)
        result.append(a)
    return tuple(result)


def full_parent(grid,e):
    hweight = 2j+(1+e*ETA)*P
    w = (2*np.sqrt(1-e*e)-1j*e*hweight)/(2*(1+e))
    a = finite_parent(*grid.coord,e,ETA,hweight,w,grid.count,.038)
    return add(a,times(BETA,reflect(a)))


def vparent(grid):
    # The signed e continuation differentiates the smooth tensors at fixed x.
    def central(e):
        return times(.5/e,add(full_parent(grid,e),times(-1,full_parent(grid,-e))))
    d = 6.e-5
    return times(1/3,add(times(4,central(d/2)),times(-1,central(d))))


def leading(grid,coef):
    return (grid.field(4,2*P,coef["c4"]),grid.field(0,1,coef["c0"],coef["nj"]),
            grid.field(2,P+1,coef["c3"]))


def binary_rhs(grid,coef):
    h,hb,g,bg = grid.h,grid.hb,grid.gamma,grid.bg
    from hertz_tangent import metric
    _,va = metric(grid,0)
    v = add(va,times(BETA,reflect(va)))
    h4,h0,h3 = leading(grid,coef)
    s4 = (-.5*einstein(bg,g,h,h)[7]-einstein(bg,v,h)[3]-einstein(bg,g,h4)[3])
    s0 = (-einstein(bg,g,h,hb)[7]-einstein(bg,v,hb)[3]-einstein(bg,h,conj(v))[3]
          -einstein(bg,g,h0)[3])
    ev = np.linalg.norm(grid.norm_rows(einstein(bg,v)[1]+einstein(bg,g,h)[3]))
    reference = np.linalg.norm(grid.norm_rows(einstein(bg,g,h)[3]))
    error = max(np.linalg.norm(x-y)/np.linalg.norm(x) for x,y in zip(grid.h,full_parent(grid,0)))
    return s4,s0,ev/reference,error


def radial_basis(x,terms):
    t = (x+1)/2
    l = Jet.value(np.log(t.c[0,0]))
    rem = t/t.c[0,0]-1
    l += rem-rem*rem/2   # E requires up to two derivatives only
    return [t**k*(l if j else 1) for k,j in terms]


def design(grid,m,w,degree,terms):
    x,u,_ = grid.coord
    mu = grid.mu
    val,der = np.polynomial.chebyshev.chebval,np.polynomial.chebyshev.chebder
    polys = [val(mu,der(np.eye(degree+1),k,axis=0)).T for k in (0,1,2)]
    du,dx = u-mu,x-grid.radius
    fns = radial_basis(x,terms)
    rv,rd,rdd = np.array([[Jet.value(f).c.get((k,0),0)*(2 if k==2 else 1)
                           for k in range(3)] for f in fns]).T
    angular = np.array(polys)
    blocks = []
    for tensor in grid.basis(m,w):
        part = []
        for f in (1,du,du*du/2,dx,dx*du,dx*dx/2):
            v = data(matrix(lambda i,j:f*tensor[i][j]),-w-1j*m,1j*m,grid.count)
            part.append(grid.norm_rows(einstein(grid.bg,v)[1]).reshape(grid.count,10))
        A,B,C,D,F,H = part
        def av(arr,i):
            return arr[:,:,None]*angular[i][:,None,:]
        va = av(A,0)+av(B,1)+av(C,2)
        vb = av(D,0)+av(F,1)
        vc = av(H,0)
        block = (va[:,:,None,:]*rv[None,None,:,None]+vb[:,:,None,:]*rd[None,None,:,None]+
                 vc[:,:,None,:]*rdd[None,None,:,None])
        blocks.append(block.reshape(10*grid.count,-1))
    return np.column_stack(blocks)


def field(grid,m,w,coeff,terms):
    x,u,_ = grid.coord
    du = u-grid.mu
    rad = radial_basis(x,terms)
    val,der = np.polynomial.chebyshev.chebval,np.polynomial.chebyshev.chebder
    out = matrix(lambda a,b:Jet.value(0))
    for tensor,cs in zip(grid.basis(m,w),coeff):
        f = Jet.value(0)
        for b,c in zip(rad,cs):
            f += b*(Jet.value(val(grid.mu,c))+du*val(grid.mu,der(c))+du*du/2*val(grid.mu,der(c,2)))
        out = matrix(lambda a,b:out[a][b]+f*tensor[a][b])
    return data(out,-w-1j*m,1j*m,grid.count)


def fit(grids,rhs,m,w,degree,terms):
    mats,vecs = [],[]
    for grid,src in zip(grids,rhs):
        vec = grid.norm_rows(src)
        norm = np.linalg.norm(vec)
        vecs.append(vec/norm)
        mats.append(design(grid,m,w,degree,terms)/norm)
    mat = np.vstack(mats)
    del mats
    vec = np.concatenate(vecs)
    col = np.linalg.norm(mat,axis=0)
    col[col<1e-14] = 1
    mat /= col
    # Rank-revealing QR is lighter than a full singular-vector decomposition.
    fit,_,rank,_ = linalg.lstsq(mat,vec,cond=2.e-11,lapack_driver="gelsy",check_finite=False)
    error = np.linalg.norm(mat@fit-vec)/np.linalg.norm(vec)
    return (fit/col).reshape(10,len(terms),degree+1),rank,error


def run(degree):
    primary = dict(np.load(WORK/"gravity_primary_metrics.npz"))
    # Laurent terms in the invariant coframe. Include the radial logarithms of
    # the two parent fields and a log multiplying the possible neutral scale shift.
    terms = [(1,0),(0,0),(-1,0),(-2,0),(0,1),(1,1)]
    train = [Grid(r,degree+8) for r in (1.35,1.8,2.5,3.8,5.8,9.,14.)]
    tests = [Grid(r,degree+13) for r in (1.57,4.7,11.2,24.)]
    sources = [binary_rhs(g,primary) for g in train+tests]
    results = {}
    with (WORK/f"gravity_tangent_{degree}.csv").open("w",newline="") as stream:
        out = csv.writer(stream)
        out.writerow("m degree rank train x heldout parent_eq parent_parity".split())
        for idx,(m,w) in enumerate(((4,2*P),(0,1))):
            cs,rank,err = fit(train,[s[idx] for s in sources[:len(train)]],m,w,degree,terms)
            results[f"c{m}"] = cs
            for g,src in zip(tests,sources[len(train):]):
                v = field(g,m,w,cs,terms)
                res = np.linalg.norm(g.norm_rows(einstein(g.bg,v)[1]-src[idx]))/np.linalg.norm(g.norm_rows(src[idx]))
                row = (m,degree,rank,err,g.radius,res,*src[2:])
                out.writerow(row)
                print(*row,flush=True)
            stream.flush()
    np.savez(WORK/f"gravity_binary_tangents_{degree}.npz",terms=terms,**results)


if __name__ == "__main__":
    run(int(sys.argv[1]) if len(sys.argv)>1 else 24)
