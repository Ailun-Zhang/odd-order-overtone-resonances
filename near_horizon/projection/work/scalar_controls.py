"""Independently integrate the unexpanded, smooth-frequency Kerr throat numerators.

Continue the lower endpoint by a Frobenius series. Compare both vertices to
the differentiated integrands on two fixed intervals and then check the upper
finite part of those tangents by subtracting their oscillatory surface term.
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
from radial import WORK,Rung,integrate_mode,horizon_coeff,polar_integrals
from scalar_wave import smooth,angular_wave,MatchedWaveMap
from scalar_inner import beta_result
import mpmath as mp
import numpy as np
from scipy import integrate


def moments(c,b,k,Y):
    end = mp.mpf(Y)/(1+mp.mpf(Y))
    beta = lambda a,b:mp.betainc(a,b,0,end)
    poly = lambda a,b:beta(a,b)+k*beta(a+1,b)
    return (poly(c,b),poly(c+1,b-1),poly(c+1,b),beta(c+1,b-1),beta(c+1,b),
            mp.diff(lambda a:poly(a,b),c),-mp.diff(lambda v:poly(c,v),b))


def analytical(Y):
    mp.mp.dps = 43
    g,d = Rung(0,0),Rung(0,1)
    p,k,c = mp.mpc(g.p),mp.mpc(d.k),1-mp.mpc(d.h)
    reg,py,pu,y0,u0,lu,lz = moments(c,2*p,k,Y)
    lin = 2*g.lin+g.lin.conjugate()-4j
    common = d.lin*y0+d.rat*u0+lin*py-d.dh*lu+2*(1-g.eta)*(p+1)*lz
    qa,qb = polar_integrals(1,1,1)
    wa,wb = angular_wave(1,1)
    step = 1e-5
    def angular_der(f):
        return (np.array(f(1+step*g.dw,1+step*d.dw))-np.array(f(1-step*g.dw,1-step*d.dw)))/(2*step)
    dq = sum(angular_der(lambda a,b:polar_integrals(a,b,1)))
    da,db = angular_der(angular_wave)
    c0 = (g.p*g.p+4)
    H = wa*c0+wb
    def dl(y):
        z = 1+y
        ky = -.5j*g.h+2*y
        dky = -.5j*g.dh+2*(g.dw+1)*y+2*y*y
        return 2*(g.a*y-1j*ky)*(g.lin+g.log/z)-2j*dky*g.a/z
    ys = np.array([0,1,2.])
    const,yl,ul = np.linalg.solve(np.column_stack((np.ones(3),ys,ys/(1+ys))),dl(ys))
    return np.array([complex((qa+qb)*common+(2*qa+dq)*reg+4*qa*py),
                     complex(H*common+(da*c0+db+wa*const)*reg+wa*(yl*py+ul*pu))])


def full(e,Y):
    g,d = Rung(0,0),Rung(0,1)
    hs = np.array([r.h+e*r.dh for r in (g,d)])
    (w,c),(wd,cd) = [r.ode_coeff(e,h) for r,h in zip((g,d),hs)]
    chi = np.sqrt(1-e*e)
    qa,qb = polar_integrals(w,wd,chi)
    wa,wb = angular_wave(chi*w,chi*wd)
    wc = 2*w-w.conjugate()
    a,n = .07,34
    v,b = horizon_coeff(c,n+1),horizon_coeff(cd,n+1)
    vy = np.polynomial.polynomial.polyder(v)
    def prod(*factors):
        out = np.ones(1)
        for q in factors:
            out = np.convolve(out,q)[:n+1]
        return out
    j = np.arange(n)
    power = hs[1]-4j*wc
    ph = prod(np.r_[1,np.cumprod((power-j)/(1+j))],np.r_[1,np.cumprod(-4j*e*wc/(1+j))])
    kp = [-.5j*hs[0],2*(1+e)*w,2*e*w]
    geom = [0,1,1]
    vol = np.array([(1+e)**2*qa+chi**2*qb,4*e*(1+e)*qa,4*e*e*qa])
    cubic = prod(ph,v,v,v.conj(),b,vol)
    wave = prod(ph,b,v.conj(),wa*(prod(geom,vy,vy)-2j*prod(kp,vy,v))+wb*prod(v,v))
    den = 1-hs[1]+np.arange(n+1)
    fp = a**den/den
    evalp = np.polynomial.polynomial.polyval
    init = [evalp(a,v),evalp(a,vy),evalp(a,b),evalp(a,np.polynomial.polynomial.polyder(b)),fp@cubic,fp@wave]
    def rhs(logy,state):
        y = np.exp(logy)
        z = y+1
        f,fy,target,ty = state[:4]
        ans = []
        for cc,R,Ry in ((c,f,fy),(cd,target,ty)):
            b0,b1,b2,c0,c1 = cc
            ans.extend((y*Ry,-((b0+b1*y+b2*y*y)*Ry+(c0+c1*y)*R)/z))
        base = y*(y/z)**(-hs[1])*z**(-4j*wc)*np.exp(-4j*e*wc*y)*target*f.conjugate()
        ans.extend((base*f*f*evalp(y,vol),
                    base*(wa*(y*z*fy*fy-2j*evalp(y,kp)*fy*f)+wb*f*f)))
        return ans
    sol = integrate.solve_ivp(rhs,(np.log(a),np.log(Y)),init,rtol=6e-13,atol=2e-15,method="DOP853")
    assert sol.success
    return sol.y[-2:,-1]


def run():
    with (WORK/"scalar_controls.csv").open("w",newline="") as f:
        out = csv.writer(f)
        out.writerow("y eps vertex analytic_first numerical_first absolute_error".split())
        for y in (2.,6.):
            exact0,der = full(0,y),analytical(y)
            for e in (.001,.0005,.00025,.000125):
                numer = (full(e,y)-exact0)/e
                for v,a,b in zip(("phi3","wave_map"),der,numer):
                    out.writerow((y,e,v,a,b,abs(a-b)))
            print("cut",y,"max first derivative error",max(abs(numer-der)))
    # At the mouth the antiderivative is proportional to Y^(1-2p).
    # Extract the constant from three adjacent cutoffs of different phases.
    p = Rung(0,0).p
    for Y in (1e5,1e7,1e9):
        cuts = Y*np.array([1.,2.,3.])
        vals = np.array([analytical(y) for y in cuts])
        design = np.column_stack((np.ones(3),cuts**(1-2*p)))
        fit = np.linalg.lstsq(design,vals,rcond=None)[0]
        truth = np.array([beta_result()[1],smooth(MatchedWaveMap(2))[0]])
        print("upper FP",Y,"error",abs(fit[0]-truth),"tails",fit[1]*(1-2*p),flush=True)


if __name__ == "__main__":
    run()
