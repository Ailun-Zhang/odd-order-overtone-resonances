"""All four radiative homogeneous exchanges from zero-data quadratic fields.

The difference between a retarded zero-data second field and the prepared
driven-tone solution obeys the homogeneous RWZ equation. Its interaction
with the first-order field is precisely a distinguishable-parent *quadratic*
Einstein source. For these four channels the published regulated source is
polynomial in the arbitrary second frequency q. We replace q by i*d_tau
on the full free waveform, without truncating its QNMs or continuum.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
import json
from math import factorial
from pathlib import Path

import numpy as np
from numpy.polynomial import polynomial as pol
from numpy.polynomial import chebyshev as ch
from scipy import linalg
from scipy.interpolate import CubicSpline
from scipy.special import roots_legendre
from threadpoolctl import threadpool_limits

from evolution_td import RWZGrid,W220,parent_coefficients
from quadratic_td_sources import CHANNELS,DATA,driving_frequency,rhs_and_observable
from quadratic_td_prepare import prepare
from quadratic_td_shoot import cc,write_csv


def cpoly(pairs):
    return np.array([complex(*z) for z in pairs])


def rhs_tensor(g,l,m):
    cfg=json.loads((DATA/f"causal_cascade_coeffs_{l}{m}.json").read_text())
    P=parent_coefficients()
    if m==4:
        P=P.conjugate()
    y=1-g.sigma
    parent=(pol.polyval(y,P),pol.polyval(y,pol.polyder(P)))
    K=np.zeros((4,2,len(y)),complex)
    for i,item in enumerate(cfg["terms"]):
        den=cpoly(item["spatial_den"])
        assert np.max(abs(cpoly(item["time_den"])-1))<1e-15 and len(item["time_den"])==1
        # Evaluate only strict exterior nodes. The regularized full sum is
        # continued to both endpoints after cancellations among terms.
        for k,por in enumerate(item["num"]):
            near=np.flatnonzero((g.sigma>0)&(g.sigma<=.5))
            far=np.flatnonzero((g.sigma>.5)&(g.sigma<1))
            cnear=(pol.polyval(g.sigma[near],cpoly(item["num_sigma"][k]))/
                   pol.polyval(g.sigma[near],cpoly(item["spatial_den_sigma"])))
            cfar=pol.polyval(y[far],cpoly(por))/pol.polyval(y[far],den)
            K[k,i%2,near]+=cnear*parent[i//2][near]
            K[k,i%2,far]+=cfar*parent[i//2][far]
    return K,cfg


def extrapolate(x,A,cut,degree):
    """Local one-sided Chebyshev fit after assembling the cancelling source."""
    A=A.copy()
    for reverse,edge in ((False,cut),(True,cut*.45)):
        v=1-x if reverse else x
        inside=np.flatnonzero(v>=edge)
        inside=inside[np.argsort(v[inside])[:degree+3]]
        outside=np.flatnonzero(v<edge)
        t=v[inside]
        c,scale=(t.max()+t.min())/2,(t.max()-t.min())/2
        vand=ch.chebvander((t-c)/scale,degree)
        extrap=ch.chebvander((v[outside]-c)/scale,degree)@np.linalg.pinv(vand)
        A[:,outside]=A[:,inside]@extrap.T
    return A


def free_moments(g,l,m,seed,t,control=None):
    n=len(g.sigma)
    if control is None:
        s=-1j*driving_frequency(m)
        R=rhs_and_observable(l,m,g.sigma)[0]
        b=np.r_[np.zeros(n),-R/g.mass]
        q0=-np.r_[seed,s*seed]
        # G(-a)=s(-a)+b for a pure *driven* quadratic mode.
        # Differentiating the known regular b avoids differentiating numerical
        # noise in the incoming initial state through three generator powers.
        initial=[q0]
        gb=b
        for k in range(3):
            initial.append(s*initial[-1]+gb)
            gb=g.generator@gb
        initial=np.stack([1j**k*z for k,z in enumerate(initial)],axis=1)
    else:
        w,u=control
        initial=np.stack([w**k*np.r_[u,-1j*w*u] for k in range(4)],axis=1)
    step=linalg.expm(g.generator*(t[1]-t[0]))
    moments=np.empty((len(t),4,n),complex)
    state=initial
    for i in range(len(t)):
        moments[i]=state[:n].T
        state=step@state
    return moments


def retarded_integral(t,val,p):
    """Inverse (i*d_tau-p) with vanishing integration constant at tau=0."""
    dt=t[1]-t[0]
    z,w=roots_legendre(6)
    off=(1+z)*dt/2
    spl=CubicSpline(t,val)
    q=spl(t[:-1,None]+off)
    increments=(-1j*dt/2)*(q@(w*np.exp(-1j*p*(dt-off))))
    out=np.zeros(val.shape,complex)
    e=np.exp(-1j*p*dt)
    for j,a in enumerate(increments):
        out[j+1]=e*out[j]+a
    return out


def TT_contact(t,mom,cfg,wp,control=None):
    term=cfg["tt0"]
    num=np.array([cpoly(z)[0] for z in term["num"]])/cpoly(term["spatial_den"])[0]
    den=cpoly(term["time_den"])
    quot,rem=pol.polydiv(num,den)
    result=sum(v*mom[:,k,0] for k,v in enumerate(quot))
    for p in pol.polyroots(den):
        residue=pol.polyval(p,rem)/pol.polyval(p,pol.polyder(den))
        inv=(mom[:,0,0]/(control-p) if control is not None else
             retarded_integral(t,mom[:,0,0],p))
        result+=residue*inv
    # tt1 = N_Lout/(N_L1 * helicity_N_L2)=1/helicity_N_L2.
    return np.exp(-1j*wp*t)*result/(6*complex(*cfg["tt1"]))


def exchange(g,l,m,seed,t,cut,degree,control=None):
    K,cfg=rhs_tensor(g,l,m)
    U=free_moments(g,l,m,seed,t,control)
    # The analytic source tables differentiate the factored masters in y=1-sigma.
    dy=-U@g.d.T
    raw=np.einsum("tkn,kn->tn",U,K[:,0])+np.einsum("tkn,kn->tn",dy,K[:,1])
    raw=extrapolate(g.sigma,raw,cut,degree)
    wp=-W220.conjugate() if m else W220
    R=raw*np.exp(-1j*wp*t[:,None])/(6*np.sqrt(6))
    h=TT_contact(t,U,cfg,wp,control[0] if control is not None else None)
    return R,h,U[:,0]


def solve_forcing(g,t,R,quadrature_order=10):
    dt=t[1]-t[0]
    n=len(g.sigma)
    step=linalg.expm(dt*g.generator)
    z,w=roots_legendre(quadrature_order)
    off=(1+z)*dt/2
    spl=CubicSpline(t,R,axis=0)
    increments=np.zeros((len(t)-1,2*n),complex)
    for d,weight in zip(off,w*dt/2):
        action=linalg.expm((dt-d)*g.generator)[:,n:]
        increments+=spl(t[:-1]+d)@(-weight*action/g.mass).T
    state=np.zeros(2*n,complex)
    wave=[0j]
    for b in increments:
        state=step@state+b
        wave.append(state[0])
    return np.array(wave)


def run(N,dt,cut,degree,suffix,base,base_file=None):
    d=np.load(DATA/f"quad_td_prepared_fields_N{N}.npz") if base=="smooth" else None
    zero=np.load(DATA/f"quad_td_retarded_fields_N{N}.npz")
    t=np.arange(round(80/dt)+1)*dt
    target=RWZGrid(N,2)
    base_name=base_file or ("cubic_td_source_22_N80_real.npz" if base=="real"
                            else "cubic_td_source_22_N96_smooth.npz")
    ref=np.load(DATA/base_name)
    sorted_channels=sorted(CHANNELS)
    base_endpoints=np.c_[ref["scri_h2"],ref["h2_sphere"]]
    seed_endpoints=[]
    total=np.zeros((len(t),N+1),complex)
    contact=np.zeros(len(t),complex)
    check=[]; waves={}
    for l,m in CHANNELS:
        g=RWZGrid(N,l,"odd" if l%2 else "even")
        preparation_residual=0.
        if base=="real":
            bounds=6*base_endpoints[sorted_channels.index((l,m))]
            s2=-1j*driving_frequency(m)
            seed,preparation_residual,_,_=prepare(g,s2,bounds,zero["t"],zero[f"master_{l}{m}"])
            prepared=g.evolve(zero["t"],initial=(seed,s2*seed),
                              drive=(rhs_and_observable(l,m,g.sigma)[0],s2),full=True)
        else:
            seed=d[f"u0_{l}{m}"]
            prepared=d[f"master_{l}{m}"]
        modal_error=np.max(abs(prepared-np.exp(-1j*driving_frequency(m)*zero["t"][:,None])*seed))
        seed_endpoints.append((sorted_channels.index((l,m)),seed[[0,-1]]/6))
        R,h,H=exchange(g,l,m,seed,t,cut,degree)
        ind=np.rint(zero["t"]/dt).astype(int)
        field_error=np.max(abs(H[ind]-zero[f"master_{l}{m}"]+prepared))
        total+=R; contact+=h
        waves[f"H3_cross_{l}{m}"]=np.sqrt(6)*solve_forcing(target,t,R)+h
        check.append(dict(N=N,dt=dt,cut=cut,degree=degree,l=l,m=m,
                          free_identity_error=field_error,
                          lower_fit_residual=preparation_residual,max_lower_modal_error=modal_error,
                          max_source=float(np.max(abs(R))),
                          max_abs_scri_cross=float(np.max(abs(waves[f"H3_cross_{l}{m}"])))))
    seed_endpoints=np.asarray([v for _,v in sorted(seed_endpoints,key=lambda z:z[0])])
    base_endpoint_difference=np.max(abs(seed_endpoints-base_endpoints))
    R0=ch.chebval(2*target.sigma-1,ch.chebfit(2*ref["sigma"]-1,ref["R"],len(ref["sigma"])-1))
    w=complex(ref["w"])
    s=-1j*w
    baseline=np.sqrt(6)*(target.evolve(t,drive=(R0,s))+complex(ref["contact"])*np.exp(s*t))
    cross=np.sqrt(6)*solve_forcing(target,t,total)+contact
    assert max(abs(cross-sum(waves.values())))<1e-8
    np.savez_compressed(DATA/f"causal_cascade_wave{suffix}.npz",N=N,dt=dt,t=t,
                        base_name=base_name,base_lower_endpoint_difference=base_endpoint_difference,
                        sigma=target.sigma,R_correction=total,H3_contact=contact,
                        H3_prepared=baseline,H3_free=cross,H3_zero_second=baseline+cross,**waves)
    write_csv(DATA/f"causal_cascade_checks{suffix}.csv",check)
    print("N,dt,cut,degree",N,dt,cut,degree,check,flush=True)


def verify_control(N,dt,cut,degree):
    from cubic_td_cascade import free_parent_440
    ref=np.load(DATA/f"cubic_td_cascade_22_N{N}.npz")
    w4=complex(ref["W440"])
    g=RWZGrid(N,4)
    u=pol.polyval(1-g.sigma,free_parent_440(w4))
    t=np.arange(round(12/dt)+1)*dt
    R,h,_=exchange(g,4,4,u,t,cut,degree,(w4,u))
    # Test input V is unit-master pair; previous 440 control used unit H4.
    ratio=np.sqrt(90)/6
    expected=ratio*ref["R"]*np.exp(-1j*ref["w"]*t[:,None])
    expected_h=ratio*np.sqrt(6)*complex(ref["contact"])*np.exp(-1j*ref["w"]*t)
    err=np.abs(R-expected)
    return dict(N=N,dt=dt,cut=cut,degree=degree,source_peak=np.max(abs(expected)),
                max_source_error=err.max(),max_scri_error=err[:,0].max(),
                max_horizon_error=err[:,-1].max(),max_TT_error=np.max(abs(h-expected_h)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--N",type=int,default=64);p.add_argument("--dt",type=float,default=.1)
    p.add_argument("--cut",type=float,default=.032);p.add_argument("--degree",type=int,default=6)
    p.add_argument("--tag",default="");p.add_argument("--control",action="store_true")
    p.add_argument("--base",choices=("smooth","real"),default="smooth")
    p.add_argument("--base-file",help="Optional independent regular source grid in data/.")
    a=p.parse_args()
    with threadpool_limits(limits=1,user_api="blas"):
        if a.control:
            print(verify_control(a.N,a.dt,a.cut,a.degree),flush=True)
        else:
            run(a.N,a.dt,a.cut,a.degree,a.tag,a.base,a.base_file)
