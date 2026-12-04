"""Inject the predicted driver into the 0305 fitted linear waveform.

The primary input and all empirical error traces are the peak/phase-aligned
uniform series written by work/fit_0305.py. Controls use the primary native
phase for linear amplitudes; derived K components are rotated to the KY frame.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from geometry import DATA, Window, Geometry, fields, write_table
from spectrum import modes


def load_variants(primary):
    variants = {}
    for path in sorted(DATA.glob('analysis_0305_*.npz')):
        name = path.stem.removeprefix('analysis_0305_')
        # The angular-grid validation traces are not independent NR realizations.
        # Preserve the native comparison families when superrest controls are added.
        if ('validation' in name or ('_SR' in name and not name.endswith('_SR')) or
                (name.endswith('_SR') and not primary.endswith('_SR'))):
            continue
        with np.load(path) as archive:
            values = {k: archive[k] for k in archive.files}
        variants[name] = values
    return variants.pop(primary), variants


def amplitudes(primary):
    data = pd.read_csv(DATA/'fit_amplitudes_0305.csv')
    data = data[(data.variant == primary) & (data.model=='a') & (data.setting=='main')]
    rec = {}
    for (t0,n), group in data.groupby(['t0_M','N']):
        group = group.sort_values('n')
        assert np.array_equal(group.n,np.arange(n+1))
        rec[int(t0),int(n)] = group.amp_re.to_numpy()+1j*group.amp_im.to_numpy()
    return rec


def common_grid(series,field,grid):
    # The fit writes the same uniform 0.1M clock for every variant. Requiring
    # exact grid agreement within floating precision prevents off-by-one alignment.
    idx = np.rint((grid-series['t_M'][0])/.1).astype(int)
    assert np.allclose(series['t_M'][idx],grid,rtol=0,atol=2e-11)
    return series[field][idx]


def phase_surrogates(grid, scale, n_draws, rng):
    """Smooth circular dephasing with the original envelope held pointwise fixed."""
    idx = np.floor((grid-grid[0])/scale).astype(int)
    frac = (grid-grid[0])/scale - idx
    knot = rng.uniform(-np.pi,np.pi,(idx[-1]+2, n_draws))
    # Shortest phase arc between adjacent uniform random knot phases.
    delta = np.angle(np.exp(1j*np.diff(knot,axis=0)))
    return np.exp(1j*(knot[idx]+frac[:,None]*delta[idx]))


def error_statistics(draws, kval):
    cut = len(draws)//2
    train, test = draws[:cut], draws[cut:]
    radius = np.quantile(abs(train),.95)
    return dict(draws_per_split=cut,
                training_null_abs_p95=radius,holdout_null_abs_p95=np.quantile(abs(test),.95),
                threshold_over_pred=radius/abs(kval),
                holdout_null_exceed=np.mean(abs(test)>radius),
                holdout_injected_exceed=np.mean(abs(test+kval)>radius),
                holdout_rms_injected_error=np.sqrt(np.mean(abs(test)**2)),
                holdout_mean_bias_over_abs_pred=abs(np.mean(test))/abs(kval))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary',required=True)
    parser.add_argument('--noise',action='append',required=True,
                        help='Aligned comparison variant used for empirical noise surrogates; repeatable.')
    parser.add_argument('--draws-per-split',type=int,default=256)
    parser.add_argument('--tag',default='',help='Optional suffix on filenames for a second primary.')
    args = parser.parse_args()
    pri, others = load_variants(args.primary)
    missing = set(args.noise)-set(others)
    if missing:
        raise ValueError(f'Missing noise waveforms {missing}. Have {sorted(others)}')
    amps = amplitudes(args.primary)
    mass = float(pri['mf']); chi = float(pri['chi']); rot = complex(pri['phase_to_ky'])
    freq = modes(chi)
    all_t = np.arange(801)*.1
    h_primary = common_grid(pri,'h_native',all_t)
    # h_ky uses each variant's independently inferred phase, clocks are referenced
    # to that variant's |h22| peak. Bring the difference into the primary native phase.
    delta = {name:common_grid(series,'h_ky',all_t)/rot-h_primary for name,series in others.items()}
    base_seed = 20261202
    rng = np.random.default_rng(base_seed)
    lengths = (4.,12.)
    phases = {(name,length): phase_surrogates(
        all_t, length, 2*args.draws_per_split, rng) for name in sorted(args.noise) for length in lengths}

    matched, truncation, noise, drift = [], [], [], []
    for start in range(21):
        window = Window(freq,mass,start)
        sl = slice(int(round(start/.1)),None)
        assert np.allclose(all_t[sl], window.t, atol=2e-11, rtol=0)
        k = complex(pri['Kpred_ref_native'])*np.exp(-1j*window.drive*(start-3.)/mass)
        h7 = window.u@amps[start,7]
        amps_at_3 = amps[3,7]*np.exp(-1j*freq*(start-3.)/mass)
        h7_anchor = window.u@amps_at_3
        h_norm = np.linalg.norm(h_primary[sl]*window.rootw)
        delta_local = {name:diff[sl] for name,diff in delta.items()}
        for n in range(3,8):
            baseline = window.u[:,:n+1]@amps[start,n]
            for model in ('c','d'):
                geo = Geometry(window,n,model)
                common = dict(primary=args.primary,t0_M=start,N=n,model=model,
                              abs_K_pred=abs(k), **fields('K_pred',k*rot))
                for name, err in [('clean',np.zeros_like(baseline)), *delta_local.items()]:
                    recovered_null = geo.fit(baseline+err)[-1]
                    coeff = geo.fit(baseline+k*window.r+err)
                    recovered = coeff[-1]
                    projected = geo.dual@err
                    err_norm = np.linalg.norm(err*window.rootw)
                    assert abs((recovered-recovered_null)-k)/abs(k)<1.e-5
                    assert abs(recovered_null-projected) < 1e-8*(1+abs(recovered_null))
                    matched.append(dict(**common,noise_trace=name,
                        **fields('K_recovered',recovered*rot),**fields('K_recovered_null',recovered_null*rot),
                        **fields('bias', (recovered-k)*rot),abs_bias_over_pred=abs(recovered-k)/abs(k),
                        relative_complex_gain_error=abs(recovered-recovered_null-k)/abs(k),
                        **fields('K0_recovered',coeff[-2]*rot if model=='d' else np.nan+1j*np.nan),
                        relative_waveform_error_L2=err_norm/h_norm,design_target_over_h=abs(k)*geo.norm/h_norm,
                        adversarial_K_error_bound=err_norm/geo.norm))

                for origin, truth in [('local_a7',h7),('fixed_peak_plus3_a7',h7_anchor)]:
                    null = geo.fit(truth)[-1]
                    yes = geo.fit(truth+k*window.r)[-1]
                    truncation.append(dict(**common,truth=origin,truth_N=7,
                                 **fields('K_recovered_null',null*rot),**fields('K_recovered',yes*rot),
                                 omission_bias_over_pred=abs(null)/abs(k),
                                 relative_complex_gain_error=abs(yes-null-k)/abs(k)))
                a0 = amps[start,n][0]
                gamma = -freq[0].imag
                # Set the initial complex frequency drift to mimic the complete
                # KY coefficient via the exponentially relaxing fundamental.
                d_omega = 1j*(2*gamma)*k/(window.D*a0)
                adiabatic = -1j*a0*d_omega*window.u[:,0]*(-np.expm1(-2*gamma*window.tau))/(2*gamma)
                coef = geo.fit(baseline+adiabatic)
                drift.append(dict(**common,**fields('fund_domega_for_Kpred',d_omega),
                                **fields('K_recovered_no_resonant_source',coef[-1]*rot),
                                **fields('K0_recovered',coef[-2]*rot if model=='d' else np.nan+1j*np.nan),
                                relative_Kpred_recovery_error=abs(coef[-1]-k)/abs(k),
                                **fields('leakage_constant_K0_to_K1',geo.dual@window.r0),
                                **fields('leakage_constant_I1_shift_to_K1',geo.dual@(window.tau*window.u[:,1]))))
                if start in (0,3,5,8,12,16,20):
                    for (name, scale), random_phase in phases.items():
                        # Free-amplitude differences are coherent and already
                        # profiled. Randomizing those would convert an innocuous
                        # amplitude change into a fictitious waveform error.
                        weighted = delta_local[name]*window.rootw
                        resid = (weighted-geo.q@(geo.q.conj().T@weighted))/window.rootw
                        samples = (geo.dual*resid)@random_phase[sl]
                        noise.append(dict(**common,noise_trace=name,phase_knot_spacing_M=scale,
                                          profiled_error_relative_L2=np.linalg.norm(resid*window.rootw)/h_norm,
                                          seed=base_seed,**error_statistics(samples,k)))
    suffix = ('_'+args.tag) if args.tag else ''
    write_table(DATA/f'injection_matched_0305{suffix}.csv',matched)
    write_table(DATA/f'injection_omitted_overtones_0305{suffix}.csv',truncation)
    write_table(DATA/f'injection_noise_surrogates_0305{suffix}.csv',noise)
    write_table(DATA/f'injection_background_0305{suffix}.csv',drift)
    print('matched/truncation/surrogate/background rows:', *(len(x) for x in (matched,truncation,noise,drift)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
