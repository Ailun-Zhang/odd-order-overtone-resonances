"""Detuned cubic ringdown scan. Run with Python 3.12 from any directory."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path
import numpy as np
from numpy.polynomial import legendre as leg
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, least_squares
from barrier import detuning, frobenius_root, modes, mode_data

DATA = Path(__file__).resolve().parents[2] / "data"
A = 0.5
SEED = 0.15 + 0.06j
EPS = 0.01  # Total odd signal divided by a, with a = 0.1.
TAU = np.arange(0., 8.00001, 0.025)
WINDOW = (2., 6.)
DEGREE = 32
TARGETS = [-.1, -.047, -.003, 0, .00003, .0003, .003, .01, .03, .047, .07, .1]

def write_csv(name, rows):
    with (DATA / name).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def parts(label, value):
    return {label + "_re": float(value.real), label + "_im": float(value.imag)}

def prepare(eta, degree):
    even, odd = modes(eta, degree, 0), modes(eta, degree, 1)
    w0, q0 = mode_data(even, 0)
    w1, q1 = mode_data(odd, 1)
    if eta == 0:
        w0, w1 = 2.1 - 0.5j, 2.1 - 1.5j
    # The degree-(3N+1) nonlinear spatial products are dealiased before projection.
    nodes, weights = leg.leggauss(2 * degree + 3)
    vander = leg.legvander(nodes, degree)
    eval_e = vander[:, even[1]]
    eval_o = vander[:, odd[1]]
    projection = ((2 * odd[1] + 1) / 2)[:, None] * eval_o.T * weights
    return even, odd, w0, w1, q0, q1, nodes, eval_e, eval_o, projection

def integrate(problem, rtol=3e-13):
    even, odd, w0, w1, q0, q1, y, ev_e, ev_o, proj = problem
    oe, oo = even[0], odd[0]
    ne, no = len(even[1]), len(odd[1])
    bounds = np.cumsum([2*ne, 2*no, 2*no])
    ue0 = 2 * np.real(np.r_[A*q0, -1j*w0*A*q0])
    uo0 = 2 * np.real(np.r_[SEED*q1, -1j*w1*SEED*q1])
    u0 = np.r_[ue0, uo0, np.zeros(4*no)]
    def rhs(t, u):
        ue, uo, pure, mixed = np.split(u, bounds)
        f, g = ev_e @ ue[:ne], ev_o @ uo[:no]
        p, m = oo @ pure, oo @ mixed
        fs = proj @ (y * f**3)
        p[no:] += fs
        # Exact odd part of y(f+g)^3 when f is even and g odd.
        m[no:] += fs + proj @ (3*y*f*g**2)
        return np.r_[oe @ ue, oo @ uo, p, m]
    atol = 0.01 * rtol
    sol = solve_ivp(rhs, (0, TAU[-1]), u0, t_eval=TAU, method="DOP853", rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)
    ue, uo, pure, mixed = np.split(sol.y, bounds, axis=0)
    waves = tuple(np.vstack([np.power(side, degrees) @ state[:len(degrees)] for side in (1,-1)])
                 for state, degrees in [(ue, even[1]), (uo, odd[1]), (pure, odd[1]), (mixed, odd[1])])
    j = odd[5][0]
    r, l = odd[4][:, j], odd[3][:, j]
    projection = np.sum(r[:no]) * (l.conj() @ mixed) / np.vdot(l, r)
    return (*waves, projection)

def close_pair_reference(problem, mixed=False, measured_projection=None):
    """Analytic forcing tones + spectral-projector/resolvent prediction at right scri."""
    even, odd, w0, w1, q0, q1, y, ev_e, ev_o, proj = problem
    op, degrees, lam, left, right, idx = odd
    size, j = len(degrees), idx[0]
    r = right[:, j]
    l = left[:, j].conj() / np.vdot(left[:, j], r)
    p = r[:, None] * l
    observer = np.r_[np.ones(size), np.zeros(size)]
    s0, s1 = -1j*w0, -1j*w1
    f, g = ev_e @ (A*q0), ev_o @ (SEED*q1)
    s_omega = 2*s0 + s0.conjugate()
    # Each entry has its complex conjugate in the real physical source.
    phasors = [(s_omega, 3*f*f*f.conj()), (3*s0, f**3)]
    if mixed:
        phasors.extend([(s0 + 2*s1, 3*f*g*g), (s0 + s1 + s1.conjugate(), 6*f*abs(g)**2),
                        (s0.conjugate() + 2*s1, 3*f.conj()*g*g)])
    forcing = [(s, np.r_[np.zeros(size), proj @ (y * coef)]) for s, coef in phasors]
    forcing += [(s.conjugate(), f.conj()) for s, f in forcing]
    freq, source = forcing[0]
    residue = observer @ r * (l @ source)
    # Deflate the measured eigenvalue; this stays regular even at eta=0.
    regular = observer @ np.linalg.solve(freq*np.eye(len(r))-op+p, source-p@source)
    D = s1 - freq
    N = residue - D * regular
    B = regular - sum((observer @ r) * (l @ f_j) / (s_j - s1) for s_j, f_j in forcing[1:])
    if measured_projection is None:
        return N, B, residue
    # Measured positive-pole projection of the mixed cubic trajectory. Remove each
    # resolved drive in this projection; restore the regular response at s_Omega.
    near = measured_projection + regular * np.exp(freq * TAU)
    for freq_j, forcing_j in forcing[1:]:
        near -= (observer @ r) * (l @ forcing_j) * np.exp(freq_j*TAU) / (freq_j - s1)
    return N, B, residue, 2*np.real(near)

def expcols(z):
    z = np.atleast_2d(z)
    return np.column_stack([column for f in z for column in (2*f.real, -2*f.imag)])

def solve_real(X, v):
    norms = np.linalg.norm(X, axis=0)
    a = np.linalg.lstsq(X / norms, v, rcond=None)[0] / norms
    return a, X @ a

def fit_matrix(X, v):
    a, curve = solve_real(X, v)
    return a[::2] + 1j*a[1::2], curve

def pair_functions(t, w1, omega, exact):
    D = 1j*(omega-w1)
    e1 = np.exp(-1j*w1*t)
    k = t if exact else -np.expm1(-D*t) / D
    return e1, e1 * k

def condition(X):
    return np.linalg.cond(X / np.linalg.norm(X, axis=0))

def fit_wave(signal, problem, window, exact, overtones=(3,5,7)):
    even, odd, w0, w1 = problem[:4]
    omega = 2*w0 - w0.conjugate()
    e1, k = pair_functions(TAU, w1, omega, exact)
    # The third harmonic and faster odd homogeneous modes have distinct frequencies.
    nuisance = [np.exp(-3j*w0*TAU)] + [np.exp(-1j*mode_data(odd, n)[0]*TAU) for n in overtones]
    xm = (TAU >= window[0]) & (TAU <= window[1])
    real_poles = [s.real for s in odd[2] if abs(s.imag) < 1e-9 and s.real > -8.5]
    def design(second):
        base = expcols([e1, second] + nuisance)
        return np.column_stack([base] + [np.exp(s*TAU) for s in real_poles])
    stable = design(k)
    pars, model_win = solve_real(stable[xm], signal[xm])
    a = pars[:4:2] + 1j * pars[1:4:2]
    residual = signal[xm] - model_win
    # One reproducible data perturbation, identical in both coordinate systems.
    noise = np.cos(1.73*TAU[xm]+.4) + .7*np.sin(4.61*TAU[xm]-.2)
    noise *= 1e-8 * np.linalg.norm(signal[xm]) / np.linalg.norm(noise)
    delta_a = solve_real(stable[xm], noise)[0]
    values = {**parts("B", a[0]), **parts("N", a[1]),
              "stable_pair_kappa": condition(stable[xm,:4]), "stable_full_kappa": condition(stable[xm]),
              "relative_fit_l2": np.linalg.norm(residual)/np.linalg.norm(signal[xm]),
              "stress_rel_wave_l2": 1e-8, "stress_abs_dB":np.linalg.norm(delta_a[:2]),
              "stress_abs_dN":np.linalg.norm(delta_a[2:4])}
    if exact:
        values.update({name: None for name in ("split_w1_re","split_w1_im","split_Omega_re","split_Omega_im",
                                                "split_pair_kappa","split_full_kappa","cancellation_ratio","stress_abs_dC1","stress_abs_dCOmega")})
    else:
        split = design(np.exp(-1j*omega*TAU))
        raw, _ = solve_real(split[xm], signal[xm])
        c = raw[:4:2] + 1j * raw[1:4:2]
        delta_c = solve_real(split[xm], noise)[0]
        values.update({**parts("split_w1", c[0]), **parts("split_Omega", c[1]),
                       "split_pair_kappa": condition(split[xm,:4]), "split_full_kappa": condition(split[xm]),
                       "cancellation_ratio": abs(c[0]+c[1])/(abs(c[0])+abs(c[1])),
                       "stress_abs_dC1":np.linalg.norm(delta_c[:2]),
                       "stress_abs_dCOmega":np.linalg.norm(delta_c[2:4])})
    return a, stable @ pars, values

def linear_only(signal, w1, window):
    mask = (TAU >= window[0]) & (TAU <= window[1])
    t, y = TAU[mask], signal[mask]
    def fit_at(w):
        x = expcols(np.exp(-1j*w*t))
        return fit_matrix(x, y)
    a, m = fit_at(w1)
    norm = np.linalg.norm(y)
    def residual(vector):
        w = complex(*vector)
        return (fit_at(w)[1] - y) / norm
    best = least_squares(residual, [w1.real, w1.imag], xtol=5e-14, ftol=5e-14, gtol=5e-14,
                         bounds=([0.1, -5.], [6., -.01]), max_nfev=150)
    w = complex(*best.x)
    af, mf = fit_at(w)
    raw_fixed = 2*np.real(a[0]*np.exp(-1j*w1*TAU))
    raw_free = 2*np.real(af[0]*np.exp(-1j*w*TAU))
    return a[0], w-w1, np.linalg.norm(y-m), np.linalg.norm(y-mf), raw_fixed, raw_free

def study_bias(problem, waves, eta, d, window, eps=EPS):
    _, _, w0, w1 = problem[:4]
    omega = 2*w0-w0.conjugate()
    nl, b, _, near = close_pair_reference(problem, mixed=True, measured_projection=waves[4])
    bo = SEED + eps*b
    linear = waves[1][0]
    mixed = waves[3][0]
    corrected = linear + eps*near
    signals = [("cubic_only", waves[2][0], waves[2][0]),
               ("mixed_total", linear + eps*mixed, eps*mixed),
               ("mixed_close_pair", corrected, corrected-linear)]
    rows, models = [], {}
    mask = (TAU >= window[0]) & (TAU <= window[1])
    for name, signal, change in signals:
        ah, shift, rf, ru, model_fixed, model_free = linear_only(signal, w1, window)
        change_norm = np.linalg.norm(change[mask])
        pred = 1j * eps*nl/bo if name != "cubic_only" else None
        rows.append({"eta": eta, "d": d, "signal": name, "a_squared":eps, "tau_min": window[0], "tau_max": window[1],
                     **parts("fixed_amplitude", ah), **parts("frequency_shift", shift),
                     "iN_over_B_re": None if pred is None else pred.real,
                     "iN_over_B_im": None if pred is None else pred.imag,
                     "relative_shift_error": None if pred is None else abs(shift-pred)/abs(pred),
                     "fixed_absorbed_power": 1-(rf/change_norm)**2, "free_absorbed_power": 1-(ru/change_norm)**2,
                     "free_reduction_of_fixed_residual_power": 1-(ru/rf)**2})
        models[name] = (model_fixed, model_free)
    models["measured_close_pair"] = corrected
    return rows, models

def eta_at(target):
    if target == 0:
        return 0.
    sign = np.sign(target)
    # The low-pole shifts are monotonic along each branch within these brackets.
    t = brentq(lambda e: detuning(sign*e, 28)[0]-abs(target), 0., 2.14, xtol=2e-13)
    return sign*t

def run():
    scan, time_rows, convergence, window_rows, bias = [], [], [], [], []
    for target in TARGETS:
        eta = eta_at(target)
        prob = prepare(eta, DEGREE)
        waves = integrate(prob)
        w0, w1 = prob[2:4]
        omega = 2*w0-w0.conjugate()
        delta = omega - w1
        d = abs(delta) / -w1.imag
        exact = eta == 0
        wf0, wf1 = (frobenius_root(w, eta, p) for p, w in enumerate((w0,w1)))
        n_ref, b_ref, residue = close_pair_reference(prob)
        two_sides = []
        for side, signal in zip((1,-1), waves[2]):
            coeff, model, stats = fit_wave(signal, prob, WINDOW, exact)
            two_sides.append(model)
            scan.append({"eta": eta, "d_target_with_eta_sign": target, "d": d, "side": side,
                         **parts("w0",w0), **parts("w1",w1), **parts("Delta",delta),
                         "w0_shooting_error":abs(w0-wf0),"w1_shooting_error":abs(w1-wf1),
                         **parts("N_resolvent",side*n_ref),**parts("B_resolvent",side*b_ref),
                         **parts("pole_residue",side*residue),**stats,
                         "N_fit_relative_error":abs(coeff[1]-side*n_ref)/abs(n_ref),
                         "B_fit_relative_error":abs(coeff[0]-side*b_ref)/abs(b_ref),
                         "max_abs_psi3":np.max(abs(signal))})
        for bounds in ((1.5,5.5),WINDOW,(2.5,6.5),(3.,7.)):
            c, _, st = fit_wave(waves[2][0],prob,bounds,exact)
            window_rows.append({"eta":eta,"d":d,"tau_min":bounds[0],"tau_max":bounds[1],
                                **parts("B",c[0]),**parts("N",c[1]),
                                "relative_fit_l2":st["relative_fit_l2"],
                                "N_fit_relative_error":abs(c[1]-n_ref)/abs(n_ref)})
        bias_models = {}
        for bounds in (WINDOW,(3.,7.)):
            rows, curves = study_bias(prob,waves,eta,d,bounds)
            bias.extend(rows)
            if bounds == WINDOW:
                bias_models = curves
        if exact:
            for eps in (.0025, .000625):
                rows, _ = study_bias(prob,waves,eta,d,WINDOW,eps=eps)
                bias.extend(row for row in rows if row["signal"] != "cubic_only")
        for i,t in enumerate(TAU):
            time_rows.append({"eta":eta,"d":d,"tau":t,"psi1_even_right":waves[0][0,i],
                              "psi1_mixed_odd_right":waves[1][0,i],
                              "psi3_right":waves[2][0,i],"psi3_left":waves[2][1,i],
                              "stable_model_right":two_sides[0][i],"stable_model_left":two_sides[1][i],
                              "cubic_fixed_w1_right":bias_models["cubic_only"][0][i],
                              "cubic_free_w1_right":bias_models["cubic_only"][1][i],
                              "mixed_total_odd_right":waves[1][0,i]+EPS*waves[3][0,i],
                              "mixed_fixed_w1_right":bias_models["mixed_total"][0][i],
                              "mixed_free_w1_right":bias_models["mixed_total"][1][i],
                              "mixed_close_pair_odd_right":bias_models["measured_close_pair"][i],
                              "mixed_close_pair_fixed_right":bias_models["mixed_close_pair"][0][i],
                              "mixed_close_pair_free_right":bias_models["mixed_close_pair"][1][i]})
        # Compare waveforms with the production run on the same output grid.
        levels = [(degree, 3e-13) for degree in (12,18,24)] + [(DEGREE, tol) for tol in (3e-10,3e-11,3e-12,3e-13)]
        for resolution, rtol in levels:
            alt = prob if resolution == DEGREE else prepare(eta,resolution)
            other = waves if (resolution,rtol) == (DEGREE,3e-13) else integrate(alt,rtol)
            n_odd = (3,5,7)
            c, _, st = fit_wave(other[2][0],alt,WINDOW,exact,overtones=n_odd)
            convergence.append({"eta":eta,"d":d,"max_degree":resolution,"rtol":rtol,
                                "w0_shooting_error":abs(alt[2]-wf0),"w1_shooting_error":abs(alt[3]-wf1),
                                "wave_max_abs_difference":np.max(np.abs(other[2]-waves[2])),
                                "wave_relative_l2_difference":np.linalg.norm(other[2]-waves[2])/np.linalg.norm(waves[2]),
                                **parts("N",c[1]),"N_fit_relative_error":abs(c[1]-n_ref)/abs(n_ref)})
        print(f"target={target:+.5f} eta={eta:+.8f} d={d:.6g} |N-Nref|/|Nref|={scan[-2]['N_fit_relative_error']:.2g}",flush=True)
    for filename, rows in [("detuning_scan.csv",scan),("detuning_waveforms.csv",time_rows),
                           ("detuning_convergence.csv",convergence),("detuning_windows.csv",window_rows),
                           ("detuning_linear_fits.csv",bias)]:
        write_csv(filename,rows)

if __name__ == "__main__":
    run()
