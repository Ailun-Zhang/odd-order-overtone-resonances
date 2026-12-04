"""Independent finite-Kerr direct source, EH surface flux, slope and Bondi checks."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
from gravity_mouth import (WORK,P,ETA,BETA,S1,K2,Grid,metric,reflect,add,times,conj,
                           exp_minus_tau,einstein,pair,calibrate,dual_tangent)
from gravity_projection import duals,right_daughter,full_parent
from fields import kerr,data
from scipy import special
import numpy as np


def test_direct(g,cal):
    a,v = metric(g,0)
    v = add(v,times(BETA,reflect(v)))
    left,dl = dual_tangent(g)
    def value(e):
        h = full_parent(g,e)
        bg = data(kerr(*g.coord,e,ETA),0,0,g.count)
        src = -.5*einstein(bg,h,h,conj(h))[7]
        return P/K2*(pair(duals(g,e),src)@cal)
    h,b = g.h,g.hb
    s = -.5*einstein(g.bg,h,h,b)[7]
    ds = (-.5*einstein(g.bg,g.gamma,h,h,b)[15]-einstein(g.bg,v,h,b)[7]
          -.5*einstein(g.bg,h,h,conj(v))[7])
    predicted = P/K2*((pair(left,ds)+pair(dl,s))@cal)
    leading = P/K2*(pair(left,s)@cal)
    rows = []
    for e in (.002,.001,.0005,.00025):
        measured = (value(e)-leading)/e
        rows.append((g.radius,e,leading,predicted,measured,abs(measured-predicted)))
    return rows


def time_reverse(g):
    x = g.radius
    t,u = (x+1)/2,(x-1)/(x+1)
    j = np.diag([-1.,1.,1.,-1.])
    j[0,1],j[3,1] = 2/(x*x-1),-1/t
    dj = np.zeros((4,4))
    dj[0,1],dj[3,1] = -4*x/(x*x-1)**2,1/(2*t*t)
    phase = u**(-S1)*t**(-4j)
    right = right_daughter(g,0)
    for h,grad,_ in (right,reflect(right)):
        deriv = np.einsum("nlij,lk->nkij",grad,j)
        d = j.T@deriv@j
        d[:,1] += dj.T@h@j+j.T@h@dj
        yield phase*(j.T@h@j),phase*d


def symp(g,a,b):
    gi = np.linalg.inv(g.bg[0])
    def lower(d):
        return (d.swapaxes(1,2)+d.transpose(0,2,3,1)-d)/2
    conn = np.einsum("nrm,nmij->nrij",gi,lower(g.bg[1]))
    def var(h,dd):
        up = gi@h@gi
        dconn = np.einsum("nrm,nmij->nrij",gi,lower(dd)-np.einsum("nab,nbij->naij",h,conn))
        return .5*np.einsum("nij,nij->n",gi,h)[:,None,None]*gi-up,dconn
    def first(v,c):
        return np.einsum("nij,nij->n",v,c[:,1])-np.einsum("nj,naja->n",v[:,1,:],c)
    da,ca = var(a[0],a[1])
    db,cb = var(b[0],b[1])
    return (4*np.pi*g.wt*(1+g.mu**2))@(first(da,cb)-first(db,ca))


def range_check(x,cal,lam,nodes=42):
    g = Grid(x,nodes)
    _,v = metric(g,0)
    a = times(lam,exp_minus_tau(add(v,times(BETA,reflect(v)))))
    v1 = P/K2*(pair(duals(g,0),einstein(g.bg,a)[1])@cal)
    v2 = P/K2*(np.array([symp(g,a,b) for b in time_reverse(g)])@cal)
    return v1,v2


def slope_check(g):
    x = g.radius
    a,v = metric(g,0)
    h,d,_ = a
    k = np.array([1.,x-1,0.,0.])
    dk = np.zeros((4,4))
    dk[:,0],dk[1,1] = -k,1.
    lowered = np.einsum("k,nkij->nij",k,d)+dk.T@h+h@dk
    daughter = right_daughter(g,0)[0]
    rel = np.linalg.norm(lowered-(2-P-2j)*daughter)/np.linalg.norm(lowered)
    a1,v1 = metric(g,1)
    de = einstein(g.bg,g.gamma,a1)[3]
    rr = np.linalg.norm(g.norm_rows(einstein(g.bg,v1)[1]+de))/np.linalg.norm(g.norm_rows(de))
    return rel,rr


def run():
    primary = dict(np.load(WORK/"gravity_primary_metrics.npz"))
    cal,_,_ = calibrate(primary,17,44,6)
    with (WORK/"gravity_exact_direct.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow("x eps density0 density1 exact_difference abs_error".split())
        for x in (2.,7.):
            g = Grid(x,44)
            rows = test_direct(g,cal)
            w.writerows(rows)
            print("direct",rows[-1],"slope and daughter residuals",slope_check(g),flush=True)
    lam = primary["nj"]
    with (WORK/"gravity_range.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow("x calibrated_density outward_EH_surface scaled_density scaled_surface".split())
        for x in (2.,4.,8.,128.,2048.,8192.,32768.,131072.,524288.,2097152.):
            v,s = range_check(x,cal,lam)
            row = x,v,s,v*x**(2*P-1),s*x**(2*P-2)*(2-2*P)
            w.writerow(row)
            print("boundary",*row,flush=True)
    for l,h in ((2.,4.),(4.,8.)):
        xs,ws = special.roots_legendre(12)
        v = sum(w*range_check(x,cal,lam)[0] for x,w in zip(l+(1+xs)*(h-l)/2,ws))*(h-l)/2
        difference = range_check(h,cal,lam)[1]-range_check(l,cal,lam)[1]
        print("volume vs EH surface",l,h,v,difference,"abs error",abs(difference-v),flush=True)
    delta = -P.imag
    env = abs(P)/(8*np.pi)*4.86378036000e-6*np.sqrt(1+4*delta*delta)
    print("Bondi eps-scaled mass,J,subleading coefficients",(1/(8*np.pi),1/(4*np.pi)),
          ((1-ETA-delta)/(8*np.pi),(1-ETA-delta/2)/(4*np.pi)))
    print("Bondi strain-unit 2M-J",-delta/(8*np.pi),"throat mass",K2/(16*np.pi),
          "predicted scale",K2/(8*np.pi),"measured",-lam)
    print("clock per d0",P/K2,"reflected max",env,"best-phase parent threshold",1/np.sqrt(2*env))


if __name__ == "__main__":
    run()
