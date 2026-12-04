"""First-order matched scalar residue. Only linear finite-spin data enter the prediction.

The rightmost independent column uses the unexpanded global forced pencil. Upper and
lower endpoint prescriptions are implemented by analytic continuation on each end.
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
from radial import WORK, Rung, MatchedScalar, horizon_coeff, polar_integrals
from deep_multidomain import Domain
import numpy as np
from scipy import integrate, special


def far_primitive(small, match, wave_map=False):
    """Return integral from s to infinity on the outgoing continuation; s=r-1."""
    mp.mp.dps = 42
    m = match.m
    big = 60.
    h = mp.mpc(match.h)
    g = mp.exp(1j*m/2)*(-mp.j*m)**(-mp.j*m)
    def wave(s):
        return g*mp.whitw(1j*m,h-.5,-1j*m*s)/s
    q0,q2 = match.q0, match.qsigma-match.q0
    def density(s,f,df,fc):
        if wave_map:
            return f*fc*(match.c0*(s*s*df**2+m*m*(1+s/2)**2*f*f)+match.cpolar*f*f)
        return (q0*(1+s)**2+q2)*f**3*fc
    def tail(order):
        x,w = special.roots_laguerre(order)
        terms = []
        for xi,wi in zip(x,w):
            s = big+mp.j*float(xi)/m
            field = wave(s)
            df = mp.diff(wave,s) if wave_map else 0.
            terms.append(float(wi)*mp.exp(float(xi))*mp.j/m*
                         density(s,field,df,mp.conj(wave(mp.conj(s)))))
        return complex(sum(terms))
    hi,lo = tail(24),tail(16)
    assert abs(hi-lo) < 2e-13
    initial = [complex(wave(big)),complex(mp.diff(wave,big)),hi]
    lam = m*m-match.delta**2-.25
    def rhs(s,u):
        f,df,_ = u
        pot = m*m*(1+s/2)**2-lam
        return df,-2*df/s-pot*f/s**2,-density(s,f,df,f.conjugate())
    sol = integrate.solve_ivp(rhs,(big,small),initial,dense_output=True,
                              rtol=1.e-13,atol=6e-16,method="DOP853")
    assert sol.success
    return lambda s:sol.sol(s)[2]


def tangent_coeff(rung,h):
    """Coefficients and their e derivatives at fixed i*nu (both roots allowed)."""
    _, coeff = rung.ode_coeff(0,h)
    dw = (-1j*h-rung.m)/2
    return np.array(coeff),np.array([0,-4j*(dw+rung.m/2),-2j*rung.m,
                            -2j*(dw+rung.m/2)-(rung.ap-rung.m)*dw,-2j*rung.m]),dw


def tangent_initial(c,dc,count=33):
    arr = horizon_coeff(c,count)
    b0,b1,b2,c0,c1 = c
    db0,db1,db2,dc0,dc1 = dc
    corr = np.zeros_like(arr)
    for j in range(count):
        prev = j-1 if j else 0   # the j=0 coefficient of the previous term is absent
        num = ((j*(j-1+b1)+c0)*corr[j]+(db1*j+dc0)*arr[j]+
               (j+1)*db0*arr[j+1])
        if j:
            num += ((j-1)*b2+c1)*corr[prev]+((j-1)*db2+dc1)*arr[prev]
        corr[j+1] = -num/((j+1)*(j+b0))
    return arr,corr


def inner(hs, cuts, wave_map=False):
    rungs = [Rung(0,n) for n in (0,1)]
    coeffs = [tangent_coeff(r,h) for r,h in zip(rungs,hs)]
    dws = [v[2] for v in coeffs]
    dwc = 2*dws[0]-dws[0].conjugate()
    # Analytic angular derivative of the complex-symmetric eigenvector. Only the
    # physical conjugate leg conjugates dw0. Differentiate w.r.t. real c at c=1.
    from radial import angular, eig
    from scipy import linalg
    free,_,mu2 = angular(0)
    ev,vs = linalg.eigh(free-mu2)
    v = vs[:,0]*np.sign(vs[0,0])
    dv = vs[:,1:]@((vs[:,1:].T@(-2*mu2)@v)/(ev[0]-ev[1:]))
    mu,wt = special.roots_legendre(72)
    ell = np.arange(2,26)
    b = (np.sqrt((2*ell+1)/2)*np.exp((special.gammaln(ell-1)-special.gammaln(ell+3))/2))[:,None]
    basis = b*special.lpmv(2,ell[:,None],mu)
    pol,dpol = v@basis,dv@basis
    q0,q2 = polar_integrals(1,1,1)
    q = q0+q2
    dqa = 3/(2*np.pi)*(wt@((1+mu*mu)*pol**3*dpol))*(dws[1]+2*dws[0]+dws[0].conjugate())
    a,order = .07,33
    def prod(*seqs):
        f = np.array([1.+0j])
        for v in seqs:
            f = np.convolve(f,v)[:order+1]
        return f
    arr0,arr1 = [tangent_initial(c,d,order) for c,d,_ in coeffs]
    t0,dt0 = arr0
    t1,dt1 = arr1
    def modes(t,dt,v,dv):
        fun = prod(t,t,t.conj(),v)
        der = prod(t,t,t.conj(),dv)+2*prod(dt,t,t.conj(),v)+prod(t,t,dt.conj(),v)
        return fun,der
    fg,dg = modes(t0,dt0,t1,dt1)
    js = np.arange(order)
    power = hs[1]-4j
    zpow = np.r_[1,np.cumprod((power-js)/(js+1))]
    lnz = np.r_[0.,(-1.)**js/(js+1)]
    tilt = -4j*dwc*lnz
    tilt[1] -= 4j
    vol = np.zeros(order+1,complex)
    vol[:2] = 2*q0+dqa,4*q0
    f0 = q*prod(fg,zpow)
    f1 = prod(zpow,q*dg+prod(fg,vol+q*tilt))
    if wave_map:
        from scalar_wave import angular_wave
        wa,wb = angular_wave(1,1)
        step = 1.e-5
        dwa,dwb = (np.array(angular_wave(1+step*dws[0],1+step*dws[1]))-
                   np.array(angular_wave(1-step*dws[0],1-step*dws[1])))/(2*step)
        def pder(s):
            return np.r_[np.polynomial.polynomial.polyder(s),0]
        kl = [-.5j*hs[0],2]
        dkl = [0,2*(1+dws[0]),2]
        dpoly = [0,1,1]
        v0 = prod(dpoly,pder(t0),pder(t0))-2j*prod(kl,pder(t0),t0)
        v1 = (2*prod(dpoly,pder(t0),pder(dt0))-2j*prod(dkl,pder(t0),t0)
              -2j*(prod(kl,pder(dt0),t0)+prod(kl,pder(t0),dt0)))
        core = wa*v0+wb*prod(t0,t0)
        dcore = dwa*v0+wa*v1+dwb*prod(t0,t0)+2*wb*prod(t0,dt0)
        fun = prod(t1,t0.conjugate(),core)
        dfun = prod(dt1,t0.conjugate(),core)+prod(t1,dt0.conjugate(),core)+prod(t1,t0.conjugate(),dcore)
        f0,f1 = prod(zpow,fun),prod(zpow,dfun+prod(fun,tilt))
    pw = 1-hs[1]+np.arange(order+1)
    fp = a**pw/pw
    val = np.polynomial.polynomial.polyval
    initial = []
    for arr in (t0,dt0,t1,dt1):
        initial.extend((val(a,arr),val(a,np.polynomial.polynomial.polyder(arr))))
    initial.extend((fp@f0,fp@f1))
    def rhs(t, state):
        y = np.exp(t)
        z = 1+y
        ans = []
        for j,(c,dc,_) in enumerate(coeffs):
            f,fy,df,dfy = state[4*j:4*j+4]
            b = c[0]+y*(c[1]+y*c[2])
            v = c[3]+c[4]*y
            db = dc[0]+y*(dc[1]+y*dc[2])
            dv = dc[3]+dc[4]*y
            ans.extend((y*fy,-(b*fy+v*f)/z,y*dfy,-(b*dfy+v*df+db*fy+dv*f)/z))
        f,df,v,dv = state[[0,2,4,6]]
        prod0 = f*f*f.conjugate()*v
        prod1 = (2*df*f*f.conjugate()+f*f*df.conjugate())*v+f*f*f.conjugate()*dv
        weight = y*(y/z)**(-hs[1])*z**(-4j)
        dvolume = 2*(1+2*y)*q0+dqa
        deriv = -4j*(dwc*np.log1p(y)+y)
        if wave_map:
            fy,dfy = state[1],state[3]
            ky,dky = -.5j*hs[0]+2*y,2*(1+dws[0])*y+2*y*y
            joint = y*z*fy*fy-2j*ky*fy*f
            djoint = 2*y*z*fy*dfy-2j*(dky*fy*f+ky*(dfy*f+fy*df))
            core = wa*joint+wb*f*f
            dcore = dwa*joint+wa*djoint+dwb*f*f+2*wb*f*df
            fun = v*f.conjugate()*core
            dfun = (dv*f.conjugate()+v*df.conjugate())*core+v*f.conjugate()*dcore
            ans.extend((weight*fun,weight*(dfun+deriv*fun)))
        else:
            ans.extend((weight*q*prod0,weight*(q*prod1+(dvolume+q*deriv)*prod0)))
        return ans
    sol = integrate.solve_ivp(rhs,(np.log(a),np.log(max(cuts))),initial,t_eval=np.log(cuts),
                              rtol=8e-13,atol=5e-15,method="DOP853")
    assert sol.success
    return sol.y[-2:]


def linear_data(eps, degree, match):
    """Scri-unit W'_omega from the value mismatch at a derivative-matched interface."""
    dom = Domain(eps,2,degree)
    ref = match.calculate(np.log(2*eps))
    nus = np.array([dom.center(ref[f"nu{n}"]) for n in (0,1)])
    hs = 1j*nus
    poles = [dom.homogeneous(v) for v in nus]
    ws = dom.sync+dom.kappa*nus
    gap,rp = dom.gap,dom.rp
    ph = rp+2*np.log(gap)
    amp = np.exp(1j*ws*ph)*np.array([f[-degree-1] for f in poles])/gap
    # The ascending compact blocks start at scri. The horizon is first node
    # in the last block. r=r_-+gap/t. The outer side of the pivot is at t_c.
    k = dom.mid
    t = dom.nodes[dom.pivot]
    rc = dom.rm+gap/t
    w1,h1 = ws[1],hs[1]
    trans = t/gap*np.exp(1j*w1*(rc+2*np.log(gap/t))-.5*h1*np.log1p(-t))
    row = poles[1].reshape(dom.nb,-1)[k]
    fr = -(t*t/gap)*dom.scale[k,0]*(dom.d[0,:]@row)
    def slope(step):
        return (dom.jump(dom.homogeneous(nus[1]+step))-
                dom.jump(dom.homogeneous(nus[1]-step)))/(2*step)
    jprime = (4*slope(1.e-4)-slope(2.e-4))/3
    wp = -(rc-rp)*(rc-dom.rm)*trans**2*fr*jprime/(amp[1]*dom.kappa)
    return dom,hs,ws,amp,wp,ref


def run():
    match = MatchedScalar(2)
    far = far_primitive(.0005,match)
    with (WORK/"scalar_match.csv").open("w",newline="") as stream:
        out = csv.writer(stream)
        out.writerow("eps degree cut_multiplier ycut scut R_leading R_inner0 R_inner1_times_eps R_outer R_prediction R_full abs_error error_over_eps leading_error_over_eps".split())
        for e in (4e-4,1e-4,2.5e-5,6.25e-6,1.5625e-6,3.90625e-7):
            for deg in (18,26):
                dom,hs,ws,amp,wp,ref = linear_data(e,deg,match)
                cuts = np.array([.55,1.])*e**(-2/3)
                integrals = inner(hs,cuts)
                wc = 2*ws[0]-ws[0].conjugate()
                norm = dom.gap*amp[0]*abs(amp[0])**2/wp*np.exp(1j*(ws[1]-wc)*(dom.rp+2*np.log(dom.gap)))
                full_row = dom.compute()
                full = complex(full_row["R_re"],full_row["R_im"])
                for j,y in enumerate(cuts):
                    scut = e*(1+2*y)
                    nr0,nr1 = norm*integrals[:,j]*np.array([1,e])
                    ext = far(scut)/(amp[1]*wp)
                    result = nr0+nr1+ext
                    err = abs(result-full)
                    out.writerow((e,deg,cuts[j]*e**(2/3),y,scut,ref["Kres"],nr0,nr1,ext,result,full,
                                  err,err/e,abs(ref["Kres"]-full)/e))
                print(e,deg,"full",full,"pred",result,"error/e",err/e,flush=True)
                stream.flush()


if __name__ == "__main__":
    run()
