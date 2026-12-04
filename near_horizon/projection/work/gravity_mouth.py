'Isolate the large-radius Einstein-range term of the decaying scale completion.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
from gravity_projection import (Grid, WORK, ETA, P, BETA, S1, K2, duals, pair, calibrate,
                               leading, field, add,times,conj,reflect,einstein)
from hertz_tangent import metric,params
import mpmath as mp
import numpy as np


def dual_tangent(g):
    x,eta = g.radius,ETA
    t,u = (x+1)/2,(x-1)/(x+1)
    lnu,lt = np.log(u),np.log(t)
    ux = 2/(x*x-1)
    ux1 = eta*(ux-x*x*ux**2)
    reg,dr = 2*lt,1/t
    reg1,dr1 = (x-1)+eta*x/t,1+eta/(2*t*t)
    t1 = eta*(lnu+x*ux)+reg
    f1 = eta*lnu+reg-reg1
    jac = np.diag([-1.,1.,1.,-1.])
    dj = np.zeros((4,4))
    jac[0,1],jac[3,1] = ux,-dr
    dj[0,1],dj[3,1] = eta*ux+ux1+dr,eta*ux+dr-dr1
    bg = g.bg[0]
    gi = np.linalg.inv(bg)
    a,da = metric(g,1)
    dgi = -gi@g.gamma[0]@gi
    dvol = np.einsum("nab,nba->n",gi,g.gamma[0])/2
    phase = np.exp(-S1*lnu-4j*lt)
    weight = 4*np.pi*g.wt*(1+g.mu**2)*phase
    left,dl = [],[]
    for h,v in ((a,da),(reflect(a),reflect(da))):
        h,v = h[0],v[0]
        lower = jac.T@h@jac
        dlower = dj.T@h@jac+jac.T@h@dj+jac.T@v@jac
        l = gi@lower@gi
        dl.append(weight[:,None,None]*(gi@dlower@gi+dgi@lower@gi+gi@lower@dgi+
                       (dvol-S1*t1+2j*f1)[:,None,None]*l))
        left.append(weight[:,None,None]*l)
    return np.array(left),np.array(dl)


def exp_minus_tau(h):
    f,d,dd = h
    g,gg = d.copy(),dd.copy()
    g[:,0] -= f
    gg[:,0] -= d
    gg[:,:,0] -= d
    gg[:,0,0] += f
    return f,g,gg


def calc(x,primary,ts,cal,nodes=42):
    grid = Grid(x,nodes)
    bg,h,b,g = grid.bg,grid.h,grid.hb,grid.gamma
    _,va = metric(grid,0)
    v = add(va,times(BETA,reflect(va)))
    vb = conj(v)
    left,dl = dual_tangent(grid)
    def project(ell,src):
        return (pair(ell,src)@cal)*P/K2
    h4,h0,_ = leading(grid,primary)
    terms = ts["terms"]
    def fields(m,w):
        cs = ts[f"c{m}"]
        z = field(grid,m,w,cs,terms)
        mask = terms[:,1]==1
        plain = terms[mask].copy()
        plain[:,1] = 0
        logcoeff = field(grid,m,w,cs[:,mask,:],plain)
        return z,logcoeff
    z4,l4 = fields(4,2*P)
    z0,l0 = fields(0,1)
    s = grid.source3(h4,h0)
    src = [(-.5*einstein(bg,g,h,h,b)[15]-einstein(bg,v,h,b)[7]-.5*einstein(bg,h,h,vb)[7]),
           -einstein(bg,g,b,h4)[7]-einstein(bg,vb,h4)[3]-einstein(bg,b,z4)[3],
           -einstein(bg,g,h,h0)[7]-einstein(bg,v,h0)[3]-einstein(bg,h,z0)[3]]
    lp = (2-ETA)*P
    logs = [(2*lp+lp.conjugate())*s[0],
            lp.conjugate()*s[1]-einstein(bg,b,l4)[3],lp*s[2]-einstein(bg,h,l0)[3]]
    lam = primary["nj"]
    # For constant f, G3(g0,gamma,h)=-2G2(gamma,h), G2(g0,v)=-Ev.
    # The unbounded part of the actual neutral source equals lambda E(f v).
    ran = lam*einstein(bg,exp_minus_tau(v))[1]
    ran_log = lam*lp*einstein(bg,exp_minus_tau(h))[1]
    # Separate the explicit lambda*N_J with N_J held at its e=0 value.
    # All of the fitted binary tangent is assigned to the sourced remainder.
    # This is a representative-dependent split within the neutral field.
    scale = times(lam,grid.nj)
    ss = -einstein(bg,h,scale)[3]
    ds = -einstein(bg,g,h,scale)[7]-einstein(bg,v,scale)[3]
    dens = np.array([*(project(left,d)+project(dl,a) for a,d in zip(s,src)),project(left,ran),
                     project(left,ds)+project(dl,ss)])
    # The target Lie pullback contributes -eta*(p+1)*log u and the same
    # coefficient times log t, including the log in its own Hertz field.
    lu = np.array([*(-ETA*(P+1)*project(left,a) for a in s),0j,-ETA*(P+1)*project(left,ss)])
    lt = np.array([*(project(left,q)-ETA*(P+1)*project(left,a) for q,a in zip(logs,s)),project(left,ran_log),
                   (lp-ETA*(P+1))*project(left,ss)])
    return np.array([dens,lu,lt])


def solve_moments(us,values,degree):
    # Remove all explicit logarithms, then integrate the three polynomials.
    # Density in du = u^(a-1)(1-u)^(b-1) [F+G log u-H log(1-u)].
    a,b = -2-S1,2*P-2
    mats = []
    for u,d in zip(us,values):
        d = d.copy()
        d[0] -= np.log(u)*d[1]-np.log1p(-u)*d[2]
        mats.append(d*2*u**(1-a)*(1-u)**(-1-b))
    mats = np.array(mats)
    mat = np.polynomial.legendre.legvander(2*us-1,degree)
    coeff = np.linalg.lstsq(mat,mats.reshape(len(us),-1),rcond=None)[0]
    rel = np.linalg.norm(mat@coeff-mats.reshape(len(us),-1))/np.linalg.norm(mats)
    coeff = coeff.reshape(degree+1,3,mats.shape[-1])
    a,b = mp.mpc(a),mp.mpc(b)
    mp.mp.dps = 48
    moments = []
    for n in range(degree+1):
        cols = [0,0,0]
        for j in range(n+1):
            w = (-1)**(n-j)*mp.binomial(n,j)*mp.binomial(n+j,j)*mp.beta(a+j,b)
            ulog = mp.digamma(a+j)-mp.digamma(a+j+b)
            tlog = mp.digamma(a+j+b)-mp.digamma(b)
            for i,f in enumerate((1,ulog,tlog)):
                cols[i] += w*f
        moments.append([complex(q) for q in cols])
    return np.einsum("ki,kij->j",np.array(moments),coeff),rel


def run(degree):
    primary = dict(np.load(WORK/"gravity_primary_metrics.npz"))
    ts = dict(np.load(WORK/f"gravity_binary_tangents_{degree}.npz"))
    cal,_,_ = calibrate(primary,17,44,6)
    with (WORK/f"gravity_mouth_{degree}.csv").open("w",newline="") as stream:
        out = csv.writer(stream)
        out.writerow("x direct_dx m4_dx neutral_dx range_dx explicit_scale_dx scaled_neutral scaled_range scaled_difference".split())
        for x in (2.,4.,8.,32.,128.,512.,2048.,8192.):
            vals = calc(x,primary,ts,cal)[0]
            fac = x**(2*P-1)
            row = x,*vals,fac*vals[2],fac*vals[3],fac*(vals[2]-vals[3])
            out.writerow(row)
            print("mouth",*row,flush=True)
    with (WORK/f"gravity_fp_{degree}.csv").open("w",newline="") as stream:
        out = csv.writer(stream)
        out.writerow("samples angular_nodes poly_degree direct m4 neutral range explicit_scale neutral_rest sum relative_fit_residual".split())
        for ns,na,width in ((18,38,.92),(23,46,.94)):
            us = (1+width*np.polynomial.chebyshev.chebgauss(ns)[0])/2
            vals = np.array([calc((1+u)/(1-u),primary,ts,cal,na) for u in us])
            for deg in (6,7,8,9):
                cf,fit = solve_moments(us,vals,deg)
                row = ns,na,deg,*cf,cf[2]-cf[4],sum(cf[:3]),fit
                out.writerow(row)
                print("fp",*row,flush=True)


if __name__ == "__main__":
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 32)
