"""Complex time-domain SXS ringdown fits. Run from any directory, with -B."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import argparse
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CONTINUED_FRACTIONS_DIR = (_RELEASE_ROOT / 'spectrum/continued_fractions')
PAIR_DIR = (_RELEASE_ROOT / 'pair_and_models/pair')
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "work" / "injection"))
from spectrum import modes
from physics.figure_phase import rotation_from_ky

REF = 3.0
DT = 0.1
CHANNELS = {"00c0": 1, "00c1": 2, "01c0": 2, "01c1": 3, "11c0": 3, "11c1": 4}


def fields(name, z):
    return {name + "_re": np.real(z), name + "_im": np.imag(z)}


@lru_cache(None)
def auxiliary(chi):
    # Get nearby seeds from the archived tracks, then solve both fractions at chi.
    from leaver import solve
    values = []
    for ell, m in [(3, 2), (2, -2)]:
        table = pd.read_csv(CONTINUED_FRACTIONS_DIR / "data" / f"qnm_{ell}{m}0.csv")
        seed = table.iloc[np.argmin(abs(table.chi - chi))]
        w, _ = solve(ell, m, 0, chi, complex(seed.Re, seed.Im), N=1600)
        values.append(w if m > 0 else -w.conjugate())
    return np.array(values)


@lru_cache(None)
def calibration():
    rows = pd.read_csv(PAIR_DIR / "data" / "nr_parent_0305.csv")
    a, b = [complex(rows.iloc[0][n+"_re"], rows.iloc[0][n+"_im"]) for n in ("A0","A1")]
    zrows = pd.read_csv(PAIR_DIR / "data" / "ky_fig3_table1_check.csv")
    z = {r.channel: complex(r.tab_re, r.tab_im) for r in zrows.itertuples()}
    return a, b, z


def exp(w, tau):
    return np.exp(-1j * w * tau)


def divided(tau, w, drive):
    d = 1j * (drive - w)
    if d == 0:
        return tau * exp(w, tau)
    return -exp(w, tau) * np.expm1(-d * tau) / d


def quad_weights(size):
    weights = np.ones(size)
    weights[[0, -1]] = 2**-0.5
    return weights


class Design:
    """SVD after column equilibration. Norms and projection use the same weights."""
    def __init__(self, cols, weights):
        self.X = np.column_stack(cols)
        self.weights = weights
        weighted = self.X * weights[:, None]
        self.norms = np.linalg.norm(weighted, axis=0)
        u, s, vh = np.linalg.svd(weighted / self.norms, full_matrices=False)
        self.rank = int(np.count_nonzero(s > s[0] * max(weighted.shape) * np.finfo(float).eps))
        self.cond = s[0] / s[-1]
        self.cond_raw = np.linalg.cond(weighted)
        self.pinv = (vh[:self.rank].conj().T / s[:self.rank]) @ u[:, :self.rank].conj().T

    def coeff(self, y):
        return (self.pinv @ (self.weights * y)) / self.norms


def prepare(file):
    native = np.load(file)
    variant = file.stem.removeprefix("0305_")
    mf, chi = float(native["mf"]), float(native["chi"])
    ws = np.array(modes(chi))
    aux = auxiliary(chi)
    t = native["t"]
    series = CubicSpline(t, native["h22"], extrapolate=False)
    # A strain integration constant or shear offset can survive into ringdown.
    # Estimate it in the native epoch first, then locate the oscillatory peak.
    late_grid = np.arange(450,1001)*DT
    tau_late = (late_grid - 45) / mf
    ldc = Design([np.ones_like(tau_late)] +
                 [exp(w, tau_late) for w in (ws[0], ws[1], *aux)],
                 quad_weights(len(tau_late)))
    dc = ldc.coeff(series(late_grid))[0]
    search = np.arange(-180,181)*DT
    j = int(np.argmax(abs(series(search)-dc)))
    assert 0 < j < len(search)-1
    peak_shift = minimize_scalar(lambda t0:-abs(series(t0)-dc),
                                 bounds=(search[j-1],search[j+1]),method="bounded",
                                 options={"xatol": 1e-11}).x
    grid = np.arange(1001)*DT
    hraw = series(grid+peak_shift)
    assert np.isfinite(hraw).all()
    h = hraw - dc
    a_pub, b_pub, zs = calibration()
    parent = {}
    for start in [12, 16, 20, 24]:
        sel = (grid >= start) & (grid <= 65)
        tau = (grid[sel] - start) / mf
        cols = [exp(w, tau) for w in (*ws[:3], *aux)]
        a = Design(cols, quad_weights(len(tau))).coeff(h[sel])[0]
        parent[start] = a * exp(ws[0], (REF - start) / mf)
    rot = (a_pub / parent[16]) / abs(a_pub / parent[16])
    fig = rotation_from_ky(grid,h)[0]
    rot_fig = np.exp(-1j*fig["phase_KY_to_NR_rad"])
    drive = 2 * ws[0] - np.conj(ws[0])
    gain = -1j * (drive - ws[1]) * zs["00c0"]
    kref = gain * abs(a_pub)**2 * a_pub
    # Empirical theory plotting band: alternative *parent* estimates at +3 in one phase convention.
    # Independent estimator variations retain phase. Published printed z used directly.
    alts = list(p * rot for p in parent.values())
    alts.append(a_pub*rot/rot_fig)
    other = pd.read_csv(PAIR_DIR / "data" / "nr_parent_0305.csv").iloc[1:]
    alts += [a_pub / abs(a_pub) * x for x in other.abs_A0]
    kradius = max(abs(gain * abs(a)**2 * a - kref) for a in alts)
    out = DATA / f"analysis_0305_{variant}.npz"
    np.savez_compressed(out, t_M=grid, h_native=h, h_raw=hraw, h_ky=h*rot, mf=mf, chi=chi,
                        phase_to_ky=rot, Kpred_ref_native=kref/rot, Kpred_band_ref=kradius,
                        A0_late_ref=parent[16], DC=dc, corrected_peak_minus_native_M=peak_shift)
    return dict(variant=variant, mf=mf, chi=chi, **fields("DC",dc), corrected_peak_minus_native_M=peak_shift,
                corrected_t_peak=float(native["t_peak"])+peak_shift, phase_to_ky_rad=np.angle(rot),
                fig_phase_to_ky_rad=np.angle(rot_fig), fig_relative_waveform_difference=fig["relative_residual_phase_only"],
                **fields("A0_late16_ref_ky",parent[16]*rot), max_parent_phase_change_rad=
                max(abs(np.angle(a/parent[16])) for a in parent.values()), Kpred_band_ref=kradius)


@dataclass
class Fitted:
    c: np.ndarray
    model: np.ndarray
    mismatch: float
    rel_resid: float


def fit(des, y, fixed, quad):
    coeff = des.coeff(y-fixed)
    hm = des.X @ coeff + fixed
    x, v = quad*y, quad*hm
    xn, vn = np.linalg.norm(x), np.linalg.norm(v)
    # Half the squared distance of unit vectors equals 1-Re(overlap).
    mm = 0.5 * np.linalg.norm(x/xn-v/vn)**2
    return Fitted(coeff, hm, mm, np.linalg.norm(x-v)/xn)


MODELS = {
    # labels: free K1, free K0, add (320, mirror 2-20), fixed cubic channels
    "a": (False, False, False, "none"), "b": (False, False, False, "one"),
    "c": (True, False, False, "none"),  "d": (True, True, False, "none"),
    "a_mix": (False, False, True, "none"), "b_mix": (False, False, True, "one"),
    "c_mix": (True, False, True, "none"), "d_mix": (True, True, True, "none"),
    "e": (True, True, True, "others"), "b_all": (False, False, True, "all"),
    "d_null": (False, True, False, "none"), "d_fixed": (False, True, False, "one"),
    "d_mix_null": (False, True, True, "none"), "d_mix_fixed": (False, True, True, "one"),
}


def scan(wave, variant, starts, end=80, step=DT, offset=True, label="main", override=None,
         restrict=None, weights_kind="uniform"):
    native_mf, native_chi = float(wave["mf"]), float(wave["chi"])
    mf, chi = override if override is not None else (native_mf, native_chi)
    ws = np.array(modes(chi))
    mix = auxiliary(chi)
    rot = complex(wave["phase_to_ky"])
    a, b, z = calibration()
    refpar = np.array([a/rot, b/rot])
    hfield = "h_native" if offset else "h_raw"
    interpolant = CubicSpline(wave["t_M"], wave[hfield], extrapolate=False)
    # If fitting an alternative mass, change the dimensionless amplitude as well as time.
    amp_scale = native_mf/mf
    results, amplitudes = [], []
    for start in starts:
        t = np.linspace(start, end, int(round((end-start)/step)) + 1)
        y = interpolant(t) * amp_scale
        assert np.isfinite(y).all(), (variant, t[[0,-1]], wave["t_M"][-1])
        tau, ref_dt = (t-start)/mf, (start-REF)/mf
        u = [exp(w,tau) for w in ws]
        other = [exp(w,tau) for w in mix]
        c0 = tau*u[0]
        par = refpar * exp(ws[:2], ref_dt)
        responses, drives, fixed = {}, {}, {}
        for ch, n in CHANNELS.items():
            i, j, k = (int(ch[idx]) for idx in (0,1,3))
            wc = ws[i]+ws[j]-ws[k].conjugate()
            drives[ch] = wc
            responses[ch] = divided(tau,ws[n],wc)
            fixed[ch] = -1j*(wc-ws[n])*z[ch]*par[i]*par[j]*par[k].conjugate()
        wc, rcol, kp = drives["00c0"], responses["00c0"], fixed["00c0"]
        refmult = exp(wc,-ref_dt)*rot
        quad = quad_weights(len(t))
        weights = quad
        if weights_kind == "residual":
            from scipy.ndimage import uniform_filter1d
            ref = Design(u[:5]+other, quad)
            resid = abs(y-ref.X @ ref.coeff(y))
            ones = np.ones(len(t))
            def smooth(x):
                return uniform_filter1d(x, int(round(5/step))|1, mode="constant")
            weights = quad/np.maximum(smooth(resid)/smooth(ones),1e-10)
            weights /= max(weights)
        for N in range(3,8):
            designs = {}
            fixed_other = sum(fixed[ch]*responses[ch] for ch,n in CHANNELS.items()
                              if ch != "00c0" and n <= N)
            for name, (free, kzero, mixing, fixed_type) in MODELS.items():
                if restrict and name not in restrict:
                    continue
                key = (free,kzero,mixing)
                cols = u[:N+1] + (other if mixing else []) + ([c0] if kzero else [])
                n_base = len(cols)
                if key not in designs:
                    designs[key] = Design(cols+([rcol] if free else []), weights)
                des = designs[key]
                block = fixed_other if fixed_type in ("all","others") else 0
                if fixed_type in ("all","one"):
                    block = block+kp*rcol
                ans = fit(des, y, block, quad)
                common = dict(variant=variant, setting=label, t0_M=start, N=N, model=name)
                row = dict(**common, mf=mf, chi=chi, tend_M=end, dt_M=step,
                           mismatch=ans.mismatch, rel_residual=ans.rel_resid, ncols=des.X.shape[1],
                           rank=des.rank, cond_norm=des.cond, cond_raw=des.cond_raw,
                           phase_to_ky_rad=np.angle(rot), **fields("Kpred_local_ky",kp*rot),
                           **fields("Kpred_ref_ky",kp*refmult),
                           Kpred_band_local=float(wave["Kpred_band_ref"])*abs(exp(wc,ref_dt)),
                           **fields("A0_native",ans.c[0]), **fields("Bd1_native",ans.c[1]))
                if kzero:
                    kval0 = ans.c[n_base-1]
                    row.update(**fields("K0_local_native",kval0), **fields("K0_local_ky",kval0*rot),
                               **fields("K0_ref_ky",kval0*rot*exp(ws[0],-ref_dt)))
                if free:
                    est = ans.c[-1]
                    row.update(**fields("K1_local_native",est),**fields("K1_local_ky",est*rot),
                               **fields("K1_ref_ky",est*refmult),
                               **fields("K1_over_parent",est/(abs(par[0])**2*par[0])),
                               **fields("K1_over_fit_parent",est/(abs(ans.c[0])**2*ans.c[0])))
                    # A unit-norm signal perturbation parallel to the partialled-out
                    # column gives this inverse coefficient sensitivity.
                    nullkey = (False,kzero,mixing)
                    if nullkey not in designs:
                        designs[nullkey] = Design(cols, weights)
                    nuisance = designs[nullkey]
                    perp = weights*(rcol-nuisance.X @ nuisance.coeff(rcol))
                    row["R_perp_fraction"] = np.linalg.norm(perp)/np.linalg.norm(weights*rcol)
                    row["Kpred_visible_over_h"] = abs(kp)*np.linalg.norm(perp)/np.linalg.norm(weights*y)
                    if name in ("c","d","d_mix"):
                        ds = Design(cols+[exp(wc,tau)], weights)
                        ss = fit(ds,y,block,quad)
                        splitK = -1j*(wc-ws[1])*ss.c[-1]
                        row.update(cond_split_norm=ds.cond,cond_split_raw=ds.cond_raw,
                                   split_K_abs_difference=abs(splitK-est),
                                   split_h_rel_difference=np.linalg.norm(quad*(ss.model-ans.model))/
                                                          np.linalg.norm(quad*y))
                results.append(row)
                if label=="main" and name in ("a","b","c","d","d_mix","e"):
                    for n, cn in enumerate(ans.c[:N+1]):
                        amplitudes.append(dict(**common,n=n,**fields("amp",cn)))
    return results, amplitudes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--primary", help="also run sensitivity fits on this variant")
    opt = parser.parse_args()
    files = sorted((DATA/"waveforms").glob("0305_*.npz"))
    files = [f for f in files if "h22" in np.load(f).files and "mf" in np.load(f).files]
    if not files:
        raise FileNotFoundError("data/waveforms/0305_*.npz")
    refs = [prepare(f) for f in files]
    pd.DataFrame(refs).to_csv(DATA/"waveform_analysis_conventions.csv",index=False)
    if opt.prepare_only:
        return
    rows, amps = [], []
    starts = np.arange(21)
    for rec in refs:
        variant = rec["variant"]
        w = np.load(DATA/f"analysis_0305_{variant}.npz")
        result, amplitudes = scan(w,variant,starts)
        rows.extend(result)
        amps.extend(amplitudes)
    pd.DataFrame(rows).to_csv(DATA/"fits_0305.csv",index=False)
    pd.DataFrame(amps).to_csv(DATA/"fit_amplitudes_0305.csv",index=False)
    if opt.primary:
        wave = np.load(DATA/f"analysis_0305_{opt.primary}.npz")
        levels = pd.DataFrame(refs).drop_duplicates(["mf","chi"])
        variations = [
            ("end60",dict(end=60)), ("dt0.2",dict(step=.2)),
            ("raw_offset",dict(offset=False)), ("residual_weighted",dict(weights_kind="residual")),
        ]
        for r in levels.itertuples():
            if abs(r.mf-float(wave["mf"]))+abs(r.chi-float(wave["chi"]))>1e-12:
                variations.append((f"remnant_{r.variant}",dict(override=(r.mf,r.chi))))
        res = []
        for label, opts in variations:
            group,_ = scan(wave,opt.primary,starts,label=label,restrict=["c","d","d_mix","e"],**opts)
            res.extend(group)
        pd.DataFrame(res).to_csv(DATA/"fit_sensitivity_0305.csv",index=False)
    print(f"Fit {len(refs)} variants, {len(rows)} primary model/window combinations.")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
