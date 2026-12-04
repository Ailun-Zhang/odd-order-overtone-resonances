"""Finite-radius Schwarzschild scalar ringdown fits, in 2M=1 units."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as cheb
from numpy.polynomial.legendre import legvander
from scipy.optimize import least_squares

from barrier import Barrier, coords, harmonics, to_cheb
from evolution import evolve_physical, frequency_response


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
OBSERVER = (-8., 8.)
DX = (0.08, 0.04, 0.02, 0.01)
TMAX = 36.
SAMPLE = 0.04
START_TIMES = (4., 5., 6., 7., 8.)
WIDTH = 14.
CENTRAL = 6.
DEFAULT = "primary"


def predict(barrier, source_exponent=None):
    mode = barrier.modes[0]
    z, _, _ = coords(np.asarray(OBSERVER))
    odd, derivative = harmonics(mode, barrier.z, barrier.p, barrier.hx)
    sigma = 2*mode.s + mode.s.conjugate() if source_exponent is None else source_exponent
    detuning = barrier.modes[1].s - sigma
    out = {}
    for kind, source in (("odd", odd[0]), ("derivative", derivative[0])):
        part, _ = frequency_response(barrier, kind, sigma, source)
        value = (part(z) if callable(part) else
                 cheb.chebval(2*z-1, to_cheb(part)))
        out[kind] = -detuning * value
    return out


def divided(u, s1, sigma):
    detuning = s1 - sigma
    return -np.exp(s1*u)*np.expm1(-detuning*u)/detuning


def background(u, start, channel, which):
    """Smooth nuisance family on a finite window; no tail power is estimated."""
    if which == "none":
        return np.empty((len(u), 0))
    # Odd source allows a decaying tail. The bare derivative has a nearly
    # static component on the left and a slow background on the right.
    power, order = (6, 3) if channel == "odd" else (0, 4)
    scale = 10.
    if which == "one_less":
        order -= 1
    if which == "one_more":
        order += 1
    if which == "scale8":
        scale = 8.
    if which == "scale12":
        scale = 12.
    chi = (start+scale)/(start+scale+u)
    # A transformed Legendre basis spans the same inverse powers as
    # chi**power,...,chi**(power+order) and improves the numerical condition.
    coord = 2*(chi-chi.min())/(chi.max()-chi.min())-1
    return chi[:,None]**power * legvander(coord, order)


def matrix(u, sn, sigma, channel, bg, start, waveform, kind, free_s=None):
    s0, s1, s2 = sn
    pole = s1 if free_s is None else free_s
    exps = [s0, pole, s2]
    if waveform == "omega_harmonic":
        exps += [s0.conjugate(), s1.conjugate(), s2.conjugate()]
    else:
        exps += [3*s0]
    tones = [np.exp(s*u) for s in exps]
    if kind == "resonant":
        tones.append(divided(u, s1, sigma))
    if kind == "separate":
        tones.append(np.exp(sigma*u))
    ntones = len(tones)
    if waveform == "full_real":
        tones = [col for tone in tones for col in (2*tone.real, -2*tone.imag)]
    mat = np.column_stack(tones)
    mat = np.column_stack((mat, background(u, start, channel, bg)))
    return mat, ntones


def linfit(mat, y):
    norms = np.linalg.norm(mat, axis=0)
    design = mat/norms
    coeff, _, rank, sv = np.linalg.lstsq(design, y, rcond=None)
    if rank != mat.shape[1]:
        raise ArithmeticError(f"Matrix rank={rank} for {mat.shape[1]} free columns")
    coeff /= norms
    return coeff, mat@coeff, sv[0]/sv[-1]


def tone_coeff(c, j, waveform):
    return complex(c[2*j], c[2*j+1]) if waveform == "full_real" else c[j]


def pair_condition(u, s1, sigma):
    def cond(v):
        return np.linalg.cond(v/np.linalg.norm(v, axis=0))
    ordinary = np.exp(s1*u)
    return (cond(np.column_stack((ordinary, np.exp(sigma*u)))),
            cond(np.column_stack((ordinary, divided(u, s1, sigma)))))


def one_fit(tau, y, sn, channel, waveform, start, bg, do_free, source_exponent=None):
    used = (tau>=start) & (tau<=start+WIDTH)
    u = tau[used]-start
    y = y[used]
    s0, s1, _ = sn
    sigma = 2*s0+s0.conjugate() if source_exponent is None else source_exponent
    d = s1-sigma
    models, coef, conditions = {}, {}, {}
    for kind in ("fixed", "resonant", "separate"):
        mat, ntone = matrix(u, sn, sigma, channel, bg, start, waveform, kind)
        c, models[kind], conditions[kind] = linfit(mat, y)
        coef[kind] = (c, ntone)
    rms = lambda x: np.sqrt(np.mean(np.abs(x)**2))
    c, ntone = coef["resonant"]
    b_loc = tone_coeff(c, 1, waveform)
    n_loc = tone_coeff(c, ntone-1, waveform)
    n = n_loc*np.exp(-sigma*start)
    b = (b_loc-n*divided(start, s1, sigma))*np.exp(-s1*start)
    cs, nsep = coef["separate"]
    source = tone_coeff(cs, nsep-1, waveform)*np.exp(-sigma*start)
    pole = tone_coeff(cs, 1, waveform)*np.exp(-s1*start)
    independent_agreement = abs(n+d*source)
    input_pair_cond = pair_condition(u, s1, sigma)
    # Pure source response absorption from the actual switch at tau=0.
    component = n*divided(tau[used], s1, sigma)
    fundamental_col = np.exp(s1*tau[used])
    if waveform == "full_real":
        component = 2*component.real
        column = np.column_stack((2*fundamental_col.real, -2*fundamental_col.imag))
    else:
        column = fundamental_col[:,None]
    _, absorbed, _ = linfit(column, component)
    shifted_prediction = 1j*n_loc/b_loc
    output = dict(
        start=start, stop=start+WIDTH, nuisance=bg, waveform=waveform,
        N_re=n.real, N_im=n.imag, B_at_switch_re=b.real, B_at_switch_im=b.imag,
        ordinary_pole_re=pole.real, ordinary_pole_im=pole.imag,
        ordinary_source_re=source.real, ordinary_source_im=source.imag,
        stable_separate_N_discrepancy=independent_agreement,
        rel_rms_fixed=rms(y-models["fixed"])/rms(y),
        rel_rms_stable=rms(y-models["resonant"])/rms(y),
        condition_fixed=conditions["fixed"], condition_separate=conditions["separate"],
        condition_stable=conditions["resonant"], pair_condition_separate=input_pair_cond[0],
        pair_condition_stable=input_pair_cond[1],
        source_energy_absorbed=1-(rms(component-absorbed)/rms(component))**2,
        local_iN_over_B_re=shifted_prediction.real, local_iN_over_B_im=shifted_prediction.imag)
    output.update(rel_rms_free="", shift_re="", shift_im="", free_at_bound="")
    if do_free:
        # Vary the prograde overtone, with its phase and amplitude reoptimized
        # together with all the other linear terms. The complex-harmonic fit
        # has a separate fixed mirror. The real fit includes the conjugate automatically.
        def free_model(params):
            a = complex(*params)
            mat, _ = matrix(u, sn, sigma, channel, bg, start, waveform, "fixed", a)
            return linfit(mat, y)[1]

        def residual(params):
            err = (free_model(params)-y)/rms(y)
            return (np.r_[err.real, err.imag] if np.iscomplexobj(y) else err)

        center = np.array((s1.real, s1.imag))
        lower, upper = center-np.array([0.2, 0.3]), center+np.array([0.2, 0.3])
        result = least_squares(residual, center, bounds=(lower, upper), ftol=3e-13,
                               gtol=3e-13, xtol=3e-13, max_nfev=90)
        found = complex(*result.x)
        shift = 1j*(found-s1)
        models["free"] = free_model(result.x)
        output.update(shift_re=shift.real, shift_im=shift.imag,
                      rel_rms_free=rms(models["free"]-y)/rms(y),
                      free_at_bound=bool(np.any(np.minimum(result.x-lower, upper-result.x)<1e-5)))
    return output, used, models


def save_csv(name, rows):
    with (DATA/name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def controlled_drive(b, sn, sigma, physical_fits):
    """Vary the drive exponent holding the Schwarzschild barrier and source fixed."""
    d = sn[1]-sigma
    gamma = -sn[1].real
    observer = (8.,)
    _,_,height = coords(np.array(observer))
    rows = []
    physical = next(r for r in physical_fits if r["dx"] == DX[-1]
                    and r["channel"] == "derivative" and r["tortoise_x"] == 8
                    and r["waveform"] == "omega_harmonic" and r["start"] == CENTRAL
                    and r["nuisance"] == DEFAULT)
    def keep(kind, requested, observed_d, s, dx, n_pred, result):
        n = complex(result["N_re"], result["N_im"])
        rows.append(dict(kind=kind, requested_d=requested, realized_d=observed_d,
                         source_s_re=s.real, source_s_im=s.imag,
                         dx=dx, tortoise_x=8., channel="derivative",
                         waveform="omega_harmonic", start=result["start"], stop=result["stop"],
                         N_re=n.real, N_im=n.imag, N_pred_re=n_pred.real,
                         N_pred_im=n_pred.imag, relative_error=abs(n/n_pred-1),
                         pole_re=result["ordinary_pole_re"], pole_im=result["ordinary_pole_im"],
                         source_re=result["ordinary_source_re"], source_im=result["ordinary_source_im"],
                         pair_condition_separate=result["pair_condition_separate"],
                         pair_condition_stable=result["pair_condition_stable"],
                         full_condition_separate=result["condition_separate"],
                         full_condition_stable=result["condition_stable"],
                         rel_rms_fixed=result["rel_rms_fixed"], rel_rms_stable=result["rel_rms_stable"]))
    keep("physical", abs(d)/gamma, abs(d)/gamma, sigma, DX[-1],
         complex(physical["N_pred_re"], physical["N_pred_im"]), physical)
    for requested in (0.03, 0.003):
        target = sn[1]-d/abs(d)*gamma*requested
        n_pred = predict(b, target)["derivative"][1]
        for dx in (0.02, 0.01):
            t, wave = evolve_physical(b, dx, tmax=32., observers=observer, offset=target-sigma)
            stride = round(SAMPLE/(0.5*dx))
            tau = t[::stride]-height[0]
            y = wave[::stride,0,2]
            for start in (5., 6., 7.):
                result, _, _ = one_fit(tau, y, sn, "derivative", "omega_harmonic",
                                       start, DEFAULT, False, target)
                keep("altered_drive", requested, abs(sn[1]-target)/gamma,
                     target, dx, n_pred, result)
    return rows


def main():
    DATA.mkdir(exist_ok=True)
    b = Barrier(52)
    sn = [m.s for m in b.modes]
    s0 = sn[0]
    sigma = 2*s0+s0.conjugate()
    d = sn[1]-sigma
    predicted = predict(b)
    _, _, heights = coords(np.asarray(OBSERVER))
    fits, wave_rows, convergence = [], [], []
    runs = {}
    for dx in DX:
        t, wave = evolve_physical(b, dx, TMAX, OBSERVER)
        step = round(SAMPLE/(0.5*dx))
        times, wave = t[::step], wave[::step]
        runs[dx] = wave
        for side, (x, height) in enumerate(zip(OBSERVER, heights)):
            tau = times-height
            for k, channel in enumerate(("odd", "derivative")):
                ome = wave[:,side,2*k]
                triple = wave[:,side,2*k+1]
                full = 2*(ome+triple).real
                raw_models = {}
                for waveform, y in [("full_real", full), ("omega_harmonic", ome)]:
                    for start in START_TIMES:
                        backgrounds = ((DEFAULT,"one_less","one_more","scale8","scale12","none")
                                       if dx == DX[-1] and start == CENTRAL else (DEFAULT,))
                        for bg in backgrounds:
                            do_free = dx == DX[-1] and bg == DEFAULT
                            result, mask, models = one_fit(
                                tau,y,sn,channel,waveform,start,bg,do_free)
                            pred = predicted[channel][side]
                            n = complex(result["N_re"], result["N_im"])
                            row = dict(dx=dx, tortoise_x=x, channel=channel, **result,
                                       N_pred_re=pred.real, N_pred_im=pred.imag,
                                       N_relative_error=abs(n/pred-1))
                            fits.append(row)
                            if do_free and start == CENTRAL and waveform == "full_real":
                                for name in ("fixed", "resonant", "free"):
                                    vals = np.full(len(times), np.nan)
                                    vals[mask] = models[name]
                                    raw_models[name] = vals
                if dx == DX[-1]:
                    for j, t in enumerate(times):
                        row = dict(t=t, tau=tau[j], tortoise_x=x, channel=channel,
                                   psi3=full[j], omega_harmonic_re=ome[j].real,
                                   omega_harmonic_im=ome[j].imag,
                                   third_harmonic_re=triple[j].real,
                                   third_harmonic_im=triple[j].imag)
                        for name, vals in raw_models.items():
                            row["fit_"+name] = "" if np.isnan(vals[j]) else vals[j]
                        wave_rows.append(row)
    for side, x in enumerate(OBSERVER):
        for j, chan in enumerate(("odd","derivative")):
            reference = 2*np.sum(runs[DX[-1]][:,side,2*j:2*j+2],axis=-1).real
            previous = None
            previous_fit = None
            tau = times-heights[side]
            window = (tau>=CENTRAL) & (tau<=CENTRAL+WIDTH)
            for lo, hi in zip(DX, DX[1:]):
                delta = (runs[lo]-runs[hi])[:,side,2*j:2*j+2]
                error = np.abs(2*delta.sum(axis=-1).real)
                value = np.max(error)
                fit_value = np.max(error[window])
                convergence.append(dict(tortoise_x=x, channel=chan, dx_coarse=lo, dx_fine=hi,
                                     max_wave_difference=value,
                                     tau_of_maximum=tau[np.argmax(error)],
                                     relative_max_difference=value/np.max(np.abs(reference)),
                                     order="" if previous is None else np.log2(previous/value),
                                     fit_window_max_difference=fit_value,
                                     fit_window_relative_max_difference=(
                                         fit_value/np.max(np.abs(reference[window]))),
                                     fit_window_order=("" if previous_fit is None else
                                                       np.log2(previous_fit/fit_value))))
                previous = value
                previous_fit = fit_value
    # One physical detuning for the specified Schwarzschild multipole.
    print("normalized detuning", abs(d)/(-sn[1].real))
    save_csv("schw_observer_fits.csv", fits)
    save_csv("schw_observer_waveforms.csv", wave_rows)
    save_csv("schw_observer_convergence.csv", convergence)
    save_csv("schw_observer_controlled_drive.csv", controlled_drive(b, sn, sigma, fits))
    for r in fits:
        if (r["dx"] == DX[-1] and r["start"] == CENTRAL and r["nuisance"] == DEFAULT
                and r["waveform"] == "full_real"):
            print(r["tortoise_x"],r["channel"],"N",complex(r["N_re"],r["N_im"]),
                  "rel error",r["N_relative_error"],"rms fixed/stable/free",
                  r["rel_rms_fixed"],r["rel_rms_stable"],r["rel_rms_free"])


if __name__ == "__main__":
    main()
