"""Einstein-Hilbert bilinear projection in a single throat chart.

Project both helicities by the time/azimuth reversal of the right daughter.
Calibrate the outgoing covector with the known physical and opposite-helicity
unit clock responses. The e=0 full-throat integrals use continued beta moments.
The finite-e annular test differentiates the left metric and measure explicitly.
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
import mpmath as mp
from gravity_tangent import (WORK,P,ETA,BETA,Grid,conj,times,add,reflect,vparent,
                              leading,field,full_parent,finite_parent)
from gravity_particular import COEF,DELTA
from radial import Rung
from fields import data, kerr, matrix, hertz, harmonic
from curvature import einstein
import numpy as np
from scipy import special

K2 = 576.4303652077  # ward mouth axial flux, physical IRG mixture
S1 = P+1+2j


def right_daughter(grid,e):
    x,mu,st = grid.coord
    if e == 0:
        r = Rung(-2,1)
        z = (x+1)/2
        rad = (x*x-1)**2*z**r.a*(1+r.k*(x-1)/(x+1))
        t = hertz(x,mu,st,S1,2,rad*harmonic(mu,COEF))
        return data(t,-S1,2j,grid.count)
    h = 2j+(1+e*ETA)*(P+1)
    w = (2*np.sqrt(1-e*e)-1j*e*h)/(2*(1+e))
    return finite_parent(x,mu,st,e,ETA,h,w,grid.count,.033)


def duals(grid,e):
    d = 1+e*ETA
    x = grid.radius
    k = e/(2*(1+e))
    omega = np.sqrt(1-e*e)/(2*(1+e))-e*ETA*k
    y = d*x
    logu = np.log((y-1)/(y+1))
    du = 2*d/(y*y-1)
    reg = e*(y-1)+2*np.log((y+1)/2)
    dr = d*(e+2/(y+1))
    t,f = d*(logu+2*k*reg),e*ETA*logu-2*omega*reg
    tx,fx = d*(du+2*k*dr),e*ETA*du-2*omega*dr
    phase = np.exp(-S1*t+2j*f)
    jac = np.diag([-1.,1.,1.,-1.])
    jac[0,1],jac[3,1] = tx,fx
    g = grid.bg[0] if e==0 else data(kerr(*grid.coord,e,ETA),0,0,grid.count)[0]
    gi = np.linalg.inv(g)
    wgt = 2*np.pi*grid.wt*np.sqrt(-np.linalg.det(g)).real/np.sqrt(1-grid.mu**2)
    a = right_daughter(grid,e)
    return np.array([phase*wgt[:,None,None]*(gi@jac.T@v[0]@jac@gi) for v in (a,reflect(a))])


def pair(left,src):
    return np.einsum("hnab,nab->h",left,src)


def clock_sources(grid):
    u = grid.mu
    x,mu,st = grid.coord
    c = data(matrix(lambda a,b:(1+mu*mu)*(a==b==0)),-1,0,grid.count)
    return [-einstein(grid.bg,c,h)[3] for h in (grid.h,reflect(grid.h))]


def reduced(grid,primary,tangents):
    """Differentiate the actual bulk projection with a fixed primed frequency."""
    bg,g,h,hb = grid.bg,grid.gamma,grid.h,grid.hb
    v = vparent(grid)
    vb = conj(v)
    h4,h0,h3 = leading(grid,primary)
    terms = tangents["terms"]
    z4,z0 = [field(grid,m,w,tangents[f"c{m}"],terms) for m,w in ((4,2*P),(0,1))]
    s = grid.source3(h4,h0)
    direct = (-.5*einstein(bg,g,h,h,hb)[15]-einstein(bg,v,h,hb)[7]-.5*einstein(bg,h,h,vb)[7])
    s4 = -einstein(bg,g,hb,h4)[7]-einstein(bg,vb,h4)[3]-einstein(bg,hb,z4)[3]
    s0 = -einstein(bg,g,h,h0)[7]-einstein(bg,v,h0)[3]-einstein(bg,h,z0)[3]
    # Dirichlet data for the cubic primary H3 are known on each interior face.
    range_source = einstein(bg,g,h3)[3]
    left = duals(grid,0)
    step = 4.e-5
    def der(delta):
        return (duals(grid,delta)-duals(grid,-delta))/(2*delta)
    dl = (4*der(step/2)-der(step))/3
    bulk = np.array([pair(left,t)+pair(dl,u) for t,u in zip((direct,s4,s0),s)])
    surf = pair(left,range_source)+pair(dl,sum(s))
    return bulk,surf


def leading_sample(u,primary,nodes):
    g = Grid((1+u)/(1-u),nodes)
    left = duals(g,0)
    h4,h0,_ = leading(g,primary)
    sx = [*clock_sources(g),*g.source3(h4,h0)]
    weight = (2/(1-u)**2)*u**(S1+2)*(1-u)**(1-2*P)
    return np.array([pair(left,s)*weight for s in sx])


def calibrate(primary,npts=14,nodes=38,degree=7):
    xs = np.polynomial.chebyshev.chebgauss(npts)[0]
    us = (1+.94*xs)/2
    vals = np.array([leading_sample(u,primary,nodes) for u in us])
    # Integrate the low-degree polynomial in u using the beta continuation
    # of u^(-s1-2) (1-u)^(2p-1), with no cutoff at the future horizon.
    mat = np.polynomial.legendre.legvander(2*us-1,degree)
    coeff,_,_,_ = np.linalg.lstsq(mat,vals.reshape(npts,-1),rcond=None)
    mp.mp.dps = 40
    al,be = -1-mp.mpc(S1),2*mp.mpc(P)
    bv = [mp.beta(al+n,be) for n in range(degree+1)]
    def moment(k):
        # P_k(2u-1) = sum_j (-1)^(k-j) binom(k,j) binom(k+j,j) u^j
        return complex(sum((-1)**(k-j)*mp.binomial(k,j)*mp.binomial(k+j,j)*bv[j] for j in range(k+1)))
    raw = (np.array([moment(i) for i in range(degree+1)])@coeff).reshape(5,2)
    residual = np.linalg.norm(mat@coeff-vals.reshape(npts,-1))/np.linalg.norm(vals)
    cal = np.linalg.solve(raw[:2],np.array([1,0]))
    return cal,raw,residual


def annulus(primary,tangents,cal,lo,hi,nr,nang):
    rs,ws = special.roots_legendre(nr)
    accum = np.zeros(4,complex)
    for x,w in zip((rs+1)*(hi-lo)/2+lo,ws):
        parts,green = reduced(Grid(x,nang),primary,tangents)
        accum += w*(np.vstack((parts,green))@cal)
    return accum*(hi-lo)/2*P/K2


def run(degree):
    primary = dict(np.load(WORK/"gravity_primary_metrics.npz"))
    tangents = dict(np.load(WORK/f"gravity_binary_tangents_{degree}.npz"))
    cal,raw,fit = calibrate(primary)
    print("clock matrix",raw[:2],"condition",np.linalg.cond(raw[:2]),"covector",cal,
          "leading protected",raw[2:]@cal,"polynomial error",fit,flush=True)
    check,raw2,err = calibrate(primary,17,44,6)
    print("second calibration",check,"relative variation",np.linalg.norm(check-cal)/np.linalg.norm(cal),
          "protected",raw2[2:]@check,"polynomial error",err,flush=True)
    with (WORK/f"gravity_projection_{degree}.csv").open("w",newline="") as stream:
        out = csv.writer(stream)
        out.writerow("degree lo hi radial_nodes angular_nodes direct m4 neutral_with_completion sum on_range_boundary effective_sum".split())
        for lo,hi in ((2.,4.),(4.,8.)):
            for nr,na in ((6,32),(10,42)):
                vals = annulus(primary,tangents,check,lo,hi,nr,na)
                row = (degree,lo,hi,nr,na,*vals[:3],sum(vals[:3]),vals[3],sum(vals[:3])-vals[3])
                out.writerow(row)
                print(*row,flush=True)
                stream.flush()


if __name__ == "__main__":
    import sys
    run(int(sys.argv[1]) if len(sys.argv)>1 else 32)
