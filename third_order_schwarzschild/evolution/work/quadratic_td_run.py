"""Retarded quadratic Schwarzschild initial-value evolutions and strain fits.

Usage: python work/quadratic_td_run.py.  Writes scri waveforms, the full real
radial histories at the two highest resolutions, and window fits (including
deliberately naive neutral fits to diagnose the cut degeneracy).
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
from scipy import optimize

from evolution_td import RWZGrid, W220
from quadratic_td_shoot import cc, write_csv
from quadratic_td_sources import CHANNELS, DATA, driving_frequency, rhs_and_observable


def continued_fraction(w, ell, overtone, depth=460):
    """Inverted axial Leaver fraction. Axial and polar spectra are isospectral."""
    sw = 4j*w
    def a(n): return (n+1)*(n+1-sw)
    def b(n): return -2*n*(n+1)+4*sw*n+2*sw-2*sw**2-ell*(ell+1)+3
    def c(n): return (n-sw)**2-4
    right = 1-np.sqrt(-4j*w/depth)
    for n in range(depth, overtone, -1):
        right = -c(n)/(b(n)+a(n)*right)
    left = 0j
    for n in range(overtone):
        left = -a(n)/(b(n)+c(n)*left)
    return b(overtone)+c(overtone)*left+a(overtone)*right


def qnms(ell):
    seeds = {
        2: [.374-.089j,.347-.274j,.301-.478j,.252-.705j,.208-.947j],
        3: [.599-.093j,.583-.281j,.552-.479j,.513-.691j,.471-.917j],
        4: [.809-.094j,.797-.284j,.773-.480j,.740-.684j,.701-.898j]}
    return np.array([optimize.newton(continued_fraction,z,args=(ell,n),
                                     tol=1e-13, maxiter=50) for n,z in enumerate(seeds[ell])])


def fit(times, field, s, poles, start, stop, n_pair, tail_model):
    """Extract C multiplying exp(s*t) at t=0 with complex least squares."""
    mask = (times>=start-1e-12)&(times<=stop+1e-12)
    t = times[mask]
    exponents = np.r_[s, -1j*poles[:n_pair], +1j*np.conj(poles[:n_pair])]
    design = np.exp((t-start)[:,None]*exponents)
    if tail_model:
        # Fixed slow exponentials span a smooth nonoscillatory background.
        # They are nuisance columns only. Their spread is a fit-model diagnostic.
        rates = np.array((.035,.085) if tail_model==2 else (.025,.07,.14))
        design = np.c_[design, np.exp(-(t-start)[:,None]*rates)]
    scales = np.linalg.norm(design,axis=0)
    normed = design/scales
    values = field[mask]
    a, _, _, singular = np.linalg.lstsq(normed,values,rcond=2e-13)
    a /= scales[:,None] if values.ndim==2 else scales
    model = design@a
    resid = np.linalg.norm(model-values,axis=0)/np.linalg.norm(values,axis=0)
    return a[0]*np.exp(-s*start), resid, singular[0]/singular[-1]


def main():
    times = .2*np.arange(401)
    fits, samples, parent_checks = [], [], []
    qc = {ell: qnms(ell) for ell in (2,3,4)}
    for N in (32,48,64,80,96,112):
        parent_grid = RWZGrid(N,2,"even")
        P = parent_grid.parent()
        s1 = -1j*W220
        evolved_parent = parent_grid.evolve(times, initial=(P,s1*P), full=True)
        exact_parent = np.exp(s1*times[:,None])*P[None,:]
        parent_checks.append(dict(N=N, max_parent_scri_error=np.max(abs(evolved_parent[:,0]-exact_parent[:,0])),
                                  max_parent_grid_error=np.max(abs(evolved_parent-exact_parent))))
        full = dict(t=times, sigma=parent_grid.sigma, parent=evolved_parent)
        for ell,m in CHANNELS:
            parity = "odd" if ell%2 else "even"
            g = RWZGrid(N,ell,parity)
            R, tt0, tt1 = rhs_and_observable(ell,m,g.sigma)
            s = -1j*driving_frequency(m)
            # Mode projection of the free first-order evolution.  Its amplitude
            # is independently checked everywhere above, including phase.
            master = g.evolve(times, drive=(R,s), full=True)
            wav = tt0*np.exp(s*times)+tt1*master[:,0]
            full[f"master_{ell}{m}"] = master
            full[f"strain_{ell}{m}"] = wav
            for t,h,v,hor in zip(times,wav,master[:,0],master[:,-1]):
                samples.append(dict(N=N,ell=ell,m=m,tau=t,**cc("strain",h),
                                    **cc("master_scri",v),**cc("master_horizon",hor)))
            for start in (0,2,4,6,8,10,12,14,16,18,20,24):
                for length in (34,48):
                    for n_pair in (2,3,4,5):
                        for n_tail in (0,2,3):
                            amp, res, cond = fit(times,wav,s,qc[ell],start,start+length,n_pair,n_tail)
                            fits.append(dict(N=N,ell=ell,m=m,start_M=start,end_M=start+length,
                                             qnm_pairs=n_pair,tail_columns=n_tail,
                                             **cc("strain_ratio",amp),relative_fit_residual=res,
                                             normalized_design_condition=cond))
            print(f"N={N}, ({ell},{m}) complete",flush=True)
        if N>=64:
            np.savez_compressed(DATA/f"quad_td_retarded_fields_N{N}.npz",**full)
    write_csv(DATA/"quad_td_retarded_scri.csv",samples)
    write_csv(DATA/"quad_td_window_fits.csv",fits)
    write_csv(DATA/"quad_td_parent_check.csv",parent_checks)
    write_csv(DATA/"quad_td_fit_frequencies.csv",[
        dict(ell=l,n=n,**cc("omega",w),abs_CF_residual=abs(continued_fraction(w,l,n)))
        for l in qc for n,w in enumerate(qc[l])])


if __name__ == "__main__":
    main()
