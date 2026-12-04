"""Check blind impulse PVs against radial propagation of each measured horizon value.

The radial characteristic equation is used only after the waveform models
and their selection are fixed. No nonlinear frequency-domain solution is read.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv

import numpy as np
from numpy.polynomial import Polynomial as P
from numpy.polynomial import polynomial as poly
from scipy.fft import dct
from numpy.polynomial.chebyshev import chebval
from threadpoolctl import threadpool_limits

from evolution_td import RWZGrid
from evolution_td_cut import A, DATA, PROBES, integrate_prompt, write
from quadratic_td_sources import source_coefficients, rhs_and_observable


def horizon_series(ell, amplitude, initial_only=False, depth=10000):
    x=P([1.,-1.])
    y=P([0.,1.])
    s=-A
    p=x**2*y
    beta=-(2*x-3*x**2+4*s*(1-2*x**2))
    if ell%2:
        w=P([1.])
        vw=ell*(ell+1)-3*x
    else:
        lam=(ell-1)*(ell+2)/2
        w=(lam+1.5*x)**2
        vw=2*lam**2*(lam+1)+3*lam**2*x+4.5*lam*x**2+2.25*x**3
    weighted=(w*p,w*beta,-vw-w*(8*s*x+16*s*s*(1+x)))
    R=np.zeros(depth+1,complex)
    if not initial_only:
        force=source_coefficients(ell,0)[0]
        vals=np.convolve(w.coef,force)
        R[:len(vals)] = vals
    out=np.zeros(depth+1,complex)
    out[0]=amplitude
    a,b,c=[v.coef for v in weighted]
    for k in range(depth):
        known=R[k]
        for i in range(2,min(k+1,len(a))):
            n=k-i+2
            known-=a[i]*n*(n-1)*out[n]
        for i in range(1,min(k+1,len(b))):
            n=k-i+1
            known-=b[i]*n*out[n]
        for i in range(min(k+1,len(c))):
            known-=c[i]*out[k-i]
        out[k+1]=known/((k+1)*(a[1]*k+b[0]))
    return out


def at_scri(coeff,x=.012,order=16):
    # Taylor-Abel Abelian extrapolation from the real exterior.
    factor=1.
    value=0j
    for k in range(order+1):
        value+=factor*poly.polyval(1-x,coeff)
        coeff=poly.polyder(coeff)
        factor*=x/(k+1)
    return value


def checks():
    with (DATA/"linear_td_cut_selected_profiles.csv").open() as f:
        rows=list(csv.DictReader(f))
    out=[]
    for label in ("primary","alt1","alt2"):
        with (DATA/f"linear_td_cut_endpoints_{label}.csv").open() as stream:
            constrained=list(csv.DictReader(stream))
        for ell in (2,3,4):
            selected=sorted((r for r in rows if r["label"]==label and int(float(r["ell"]))==ell),
                            key=lambda r:float(r["sigma"]))
            profiles=np.array([complex(float(r["PV_re"]),float(r["PV_im"])) for r in selected])
            response=horizon_series(ell,profiles[-1])
            hom=horizon_series(ell,1.,initial_only=True)
            g_scri=at_scri(hom)
            adjustment=(profiles[0]-at_scri(response))/g_scri
            new_h=profiles[-1]+adjustment
            correct_row=next(r for r in constrained if int(r["ell"])==ell and int(r["m"])==0)
            correct_row.update(master_horizon_re=new_h.real,master_horizon_im=new_h.imag,
                               fit="causal_impulse_scri_anchor")
            for x, observed in zip(PROBES,profiles):
                if x==0:
                    predicted=at_scri(response)
                    spread=max(abs(at_scri(response,s,o)-predicted)
                               for s,o in ((.015,18),(.010,12),(.016,14)))
                    sensitivity=at_scri(hom)
                else:
                    predicted=poly.polyval(1-x,response)
                    spread=0
                    sensitivity=poly.polyval(1-x,hom)
                out.append(dict(selection=label,ell=ell,sigma=x,trace_PV_re=observed.real,
                                trace_PV_im=observed.imag,predicted_from_horizon_re=predicted.real,
                                predicted_from_horizon_im=predicted.imag,
                                horizon_to_probe_sensitivity=sensitivity.real,
                                crosscheck_abs=abs(predicted-observed),scri_extrap_spread=spread,
                                scri_anchored_horizon_re=new_h.real,scri_anchored_horizon_im=new_h.imag,
                                horizon_adjustment_abs=abs(adjustment),
                                scri_anchored_probe_abs=abs(predicted+adjustment*sensitivity-observed)))
        write(f"linear_td_cut_endpoints_{label}_constrained.csv",constrained)
    write("linear_td_cut_radial_crosscheck.csv",out)


def quad_audit():
    t=np.arange(0.,24.0001,1./64)
    out=[]
    for n in (64,96):
        for ell in (2,3,4):
            grid = RWZGrid(n,ell,"odd" if ell%2 else "even")
            shape,_,_ = rhs_and_observable(ell,0,grid.sigma)
            field = grid.evolve(t,initial=(0.,-shape/grid.mass),full=True)
            cf = dct(field,type=1,axis=1)/n
            cf[:,[0,-1]] *= .5
            weighted = chebval(1-2*PROBES,cf.T)*np.exp(A*t[:,None])
            for stop in [8,16,24]:
                cut=t<=stop
                fine=integrate_prompt(t[cut],weighted[cut],1)
                for stride in [2,4,8,16]:
                    delta=abs(fine-integrate_prompt(t[cut],weighted[cut],stride))
                    out.extend(dict(N=n,ell=ell,t_split=stop,sigma=x,step_M=stride/64,
                                    delta_from_dt_1_over_64=v) for x,v in zip(PROBES,delta))
    write("linear_td_cut_prompt_quadrature.csv",out)


if __name__=="__main__":
    with threadpool_limits(1):
        checks()
        quad_audit()
