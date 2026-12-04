"""Infer on-cut transfers from real causal impulse traces, and stress-test identifiability.

Fits use only time samples and linear QNM frequencies. No forced radial
solution or lateral-contour result enters this module. All masters here use
unit-Zerilli parent normalization. Observation points include both endpoints.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path

import numpy as np
from scipy.integrate import newton_cotes, simpson
from scipy.special import expi
from threadpoolctl import threadpool_limits

from evolution_td import RWZGrid, W220
from quadratic_td_sources import rhs_and_observable


DATA = Path(__file__).resolve().parents[1]/"data"
A = -2*W220.imag
PROBES = np.linspace(0.,1.,5)


def write(name, rows):
    with (DATA/name).open("w", newline="", encoding="utf-8") as f:
        tab = csv.DictWriter(f, fieldnames=list(rows[0]))
        tab.writeheader()
        tab.writerows(rows)


def impulse_traces(order, times):
    signals = []
    for ell in [2,3,4]:
        grid = RWZGrid(order,ell,"odd" if ell%2 else "even")
        shape, _, _ = rhs_and_observable(ell,0,grid.sigma)
        # For R delta(t), integrate the divided PDE across t=0.
        state = grid.evolve(times,(0.,-shape/grid.mass),full=True)
        from scipy.fft import dct
        from numpy.polynomial.chebyshev import chebval
        coeff = dct(state, type=1, axis=1)/order
        coeff[:,[0,-1]] *= .5
        signals.append(chebval(1-2*PROBES,coeff.T))
    out=np.stack(signals,axis=0)
    np.savez_compressed(DATA/f"linear_td_cut_impulse_N{order}.npz",
                        times=times, sigma=PROBES, ell=[2,3,4], impulse=out)
    return out


def frequencies(ell):
    with (DATA/"quad_td_fit_frequencies.csv").open() as stream:
        return np.array([-1j*complex(float(r["omega_re"]),float(r["omega_im"]))
                         for r in csv.DictReader(stream) if int(r["ell"])==ell])


def integrate_prompt(times, values, stride):
    """Composite closed 9-node Newton-Cotes, on exact uniform time knots."""
    times=times[::stride]
    values=values[::stride]
    if (len(times)-1)%8:
        raise ValueError("Prompt interval must contain a multiple of eight steps")
    weights = newton_cotes(8, equal=1)[0]*(times[1]-times[0])
    chunks = np.lib.stride_tricks.sliding_window_view(values,9,axis=0)[::8]
    return np.sum(chunks@weights,axis=0)


def fit(times, impulse, rates, tau0, tau_end, scale, p, terms, count):
    """Analytic PV for a sum of smooth gamma densities and known complex poles.

    For the continuum surrogate f_k(u)=(T/(T+u))^k starting at u=t-tau0,
    J_k=PV L[f_k](-a) has J_1=-T exp(-aT) Ei(aT)
    and J_(k+1)=(T+a T J_k)/k. The prompt segment is integrated directly.
    """
    t = times[times>=tau0]-tau0
    obs = impulse[times>=tau0]
    rates = np.r_[rates[:count], rates[:count].conjugate()]
    pole = np.exp(t[:,None]*rates)
    k = np.arange(p,p+terms)
    tail = (scale/(t[:,None]+scale))**k
    design = np.column_stack((pole,tail))
    mask = (t<=(tau_end-tau0)) & ((np.arange(len(t))%4)==0)
    # Relative tail accuracy matters for analytic continuation. A soft weight
    # avoids giving tiny late tails unlimited leverage in noisy channels.
    weight = (1+t/(tau0+30.))**min(p,4)
    matrix = design[mask]*weight[mask,None]
    norms = np.linalg.norm(matrix,axis=0)
    scaled = matrix/norms
    sv = np.linalg.svd(scaled, compute_uv=False)
    coeff = np.linalg.lstsq(scaled,obs[mask]*weight[mask,None],rcond=1e-12)[0]/norms[:,None]
    prediction = design@coeff
    j = np.empty(k[-1])
    j[0] = -scale*np.exp(-A*scale)*expi(A*scale)
    for index in range(1,len(j)):
        j[index] = (scale+A*scale*j[index-1])/index
    early = times<=tau0
    integrand = impulse[early]*np.exp(A*times[early,None])
    imp = integrate_prompt(times[early],integrand,1)
    prompt_delta = abs(imp-integrate_prompt(times[early],integrand,2))
    simpson_delta = abs(imp-simpson(integrand, x=times[early], axis=0))
    pv = imp+np.exp(A*tau0)*(np.r_[1/(-A-rates),j[k-1]]@coeff)
    fullabs = abs(impulse).max(axis=0)
    err = abs(prediction-obs)
    train = err[mask].max(axis=0)/fullabs
    hold = err[t>tau_end-tau0].max(axis=0)/fullabs
    return pv, train, hold, sv[0]/sv[-1], prompt_delta, simpson_delta


def ambiguity(times, ys, high, order):
    """Analytic narrow-band stress test for a trace-only continuous-spectrum inverse.

    Add opposite equal integrated weights +/-d*eps/2 in two uniform density
    intervals of halfwidth eps/4 centred on a+eps and a-eps. Their PV at -a
    is exactly d after normalizing by log(5/3)/(1/2). The total and t=0
    impulse vanish. Any desired shift can be hidden by decreasing eps.
    """
    out=[]
    norm=np.log(5/3)/.5
    for ell, trace, reference in zip([2,3,4],ys,high):
        size = abs(reference[:,0]).max()
        gap = abs(trace[:,0]-reference[:,0]).max()
        # Nominal O(1%) transfer shift in the natural impulse timescale 1/a.
        d = .01*size/A
        for eps in [.01,.003,.001,.0003,.0001,.00003,.00001,.000003,.000001]:
            z = eps*times/4
            spread = np.ones_like(z)
            spread[1:] = np.sinh(z[1:])/z[1:]
            perturb = -d*eps/norm*np.exp(-A*times)*np.sinh(eps*times)*spread
            out.append(dict(ell=ell, N=order, lambda_center=A, eps=eps,
                            density_halfwidth=eps/4, prescribed_PV_shift=d,
                            max_impulse_abs=size, max_time_perturbation=abs(perturb).max(),
                            time_perturbation_over_peak=abs(perturb).max()/size,
                            max_grid_disagreement=gap,
                            perturbation_over_grid_disagreement=abs(perturb).max()/gap))
    return out


def main():
    times = np.arange(0.,500.01,.125)
    low, high = [impulse_traces(n,times) for n in (64,96)]
    rows=[]
    for n, obsset in [(64,low),(96,high)]:
        for ell, obs in zip([2,3,4],obsset):
            rates=frequencies(ell)
            for tau0 in (8.,16.,24.):
                for scale in (12.,24.,48.):
                    for power in (2,ell+1,ell+2):
                        for k in (5,8,11):
                            for count in (3,5):
                                m,tr,ho,cond,pd,sd=fit(times,obs,rates,tau0,300.,scale,power,k,count)
                                for i,x in enumerate(PROBES):
                                    rows.append(dict(N=n,ell=ell,sigma=x,t_start=tau0,t_train_end=300,
                                                     t_test_end=500,scale=scale,power=power,terms=k,
                                                     qnm_pairs=count, PV_re=m[i].real,PV_im=m[i].imag,
                                                     train_max_err_over_peak=tr[i],test_max_err_over_peak=ho[i],
                                                     prompt_stride_difference=pd[i],
                                                     simpson_minus_NC_abs=sd[i],scaled_condition=cond))
    write("linear_td_cut_pv_fits.csv",rows)
    write("linear_td_cut_pv_ambiguity.csv",ambiguity(times,low,high,64))
    for ell,obs in zip([2,3,4],high):
        val=[abs(obs[round(t/.125),0]) for t in [100,200,300,400,500]]
        print("tail",ell,val)


if __name__=="__main__":
    with threadpool_limits(1):
        main()
