"""Fit the retarded finite-radius waveforms. Each side is fitted independently."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv

import numpy as np

from retarded import ROOT, S0, S1, N1


DATA = ROOT / "data"
CENTRAL = (3.0, 13.0)
WINDOWS = [CENTRAL, (2.0, 12.0), (2.52, 12.52), (4.0, 13.0)]


def read_curves(path):
    groups = {}
    with path.open(newline="") as fp:
        for row in csv.DictReader(fp):
            key = (row["seed"], float(row["x"]), int(row["order"]))
            groups.setdefault(key, []).append([float(row[k]) for k in
                                               ("tau", "psi1", "psi3", "scri_radial_slope")])
    return {key: np.array(val).T for key, val in groups.items()}


def fit(t, signal, seed, window, include):
    start, stop = window
    selection = (t >= start - 1e-9) & (t <= stop + 1e-9)
    time = t[selection] - start
    poles = [(S1, 0), (3 * S0, 0), (S1 - 2, 0), (S1 - 2, 1), (3 * S0 - 2, 0)]
    if include:
        poles.insert(0, (S1, 1))
    if seed == "mixed":
        poles.extend([(S0, 0), (S0 - 2, 0), (S0 - 2, 1), (3 * S0 - 1, 0)])
    columns = []
    for pole, power in poles:
        val = 2 * np.exp(pole * time) * time**power
        columns.extend([val.real, -val.imag])
    # The vertex has endpoint singularities and generates a static response
    # and integer decay rates at finite radius. These are allowed to float.
    columns.extend([np.exp(-k * time) for k in range(5)])
    weights = np.exp(time)
    mat = np.column_stack(columns)
    design = weights[:, None] * mat
    norms = np.linalg.norm(design, axis=0)
    signal = signal[selection]
    baseline = signal[-1]
    data = weights * (signal - baseline)
    scaled, _, rank, sv = np.linalg.lstsq(design / norms, data, rcond=1e-14)
    if rank != mat.shape[1]:
        raise ValueError(f"rank loss in {seed}, {window}, {include}")
    coeff = scaled / norms
    model = baseline + mat @ coeff
    n = (coeff[0] + 1j * coeff[1]) * np.exp(-S1 * start) if include else 0j
    err = model - signal
    return {"n": n, "model": model, "selection": selection,
            "wr": np.linalg.norm(weights * err) / np.linalg.norm(data),
            "rms": np.sqrt(np.mean(err**2)), "cond": sv[0] / sv[-1]}


def main():
    groups = read_curves(DATA / "derivative_quadrature.csv")
    pairs = sorted({(seed, x) for seed, x, order in groups})
    with (DATA / "derivative_waveforms.csv").open("w", newline="") as fc, \
         (DATA / "derivative_fits.csv").open("w", newline="") as ff, \
         (DATA / "derivative_summary.csv").open("w", newline="") as fs:
        curves, fits, summary = csv.writer(fc), csv.writer(ff), csv.writer(fs)
        curves.writerow(["seed", "x", "tau", "t", "psi1", "psi3", "predicted_secular_component",
                         "fit_with_secular", "fit_without_secular", "scri_radial_slope"])
        fits.writerow(["seed", "x", "quadrature_order", "start_tau", "end_tau", "has_secular",
                       "N_re", "N_im", "N_pred_re", "N_pred_im", "relative_error",
                       "weighted_relative_rms", "unweighted_rms", "normalized_condition"])
        summary.writerow(["seed", "x", "N_re", "N_im", "N_pred_re", "N_pred_im",
                          "relative_error", "resolution_abs_spread", "window_abs_spread",
                          "max_abs_spread", "relative_weighted_rms_with", "relative_weighted_rms_without",
                          "max_psi3_difference_16_20", "max_psi3_difference_20_24"])
        for seed, x in pairs:
            pred = N1 * np.tanh(x)
            measurements = {}
            for order in [16, 20, 24]:
                t, f1, f3, gslope = groups[seed, x, order]
                for window in WINDOWS:
                    for include in [False, True]:
                        a = fit(t, f3, seed, window, include)
                        n = a["n"]
                        fits.writerow([seed, x, order, *window, int(include),
                                       n.real if include else "", n.imag if include else "",
                                       pred.real, pred.imag, abs(n / pred - 1) if include else "",
                                       a["wr"], a["rms"], a["cond"]])
                        measurements[order, window, include] = a
            wfit = measurements[24, CENTRAL, True]
            ofit = measurements[24, CENTRAL, False]
            wmod = np.full_like(t, np.nan)
            omod = np.full_like(t, np.nan)
            wmod[wfit["selection"]] = wfit["model"]
            omod[ofit["selection"]] = ofit["model"]
            predterm = 2 * (pred * t * np.exp(S1 * t)).real
            tt = t + np.logaddexp(x, -x) - np.log(2)
            for k in range(len(t)):
                curves.writerow([seed, x, t[k], tt[k], f1[k], f3[k], predterm[k],
                                 wmod[k] if np.isfinite(wmod[k]) else "",
                                 omod[k] if np.isfinite(omod[k]) else "", gslope[k]])
            n = wfit["n"]
            res_spread = max(abs(n - measurements[o, CENTRAL, True]["n"]) for o in [16, 20])
            win_spread = max(abs(n - measurements[24, win, True]["n"]) for win in WINDOWS)
            grid_changes = [np.max(abs(groups[seed, x, o1][2] - groups[seed, x, o2][2]))
                            for o1, o2 in [(16, 20), (20, 24)]]
            summary.writerow([seed, x, n.real, n.imag, pred.real, pred.imag, abs(n / pred - 1),
                              res_spread, win_spread, max(res_spread, win_spread), wfit["wr"],
                              ofit["wr"], *grid_changes])
    far = read_curves(DATA / "derivative_far.csv")
    with (DATA / "derivative_radial.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["seed", "side", "tau", "psi3_r11", "psi3_bondi", "outward_slope", "slope_prediction", "difference"])
        for seed in ["localized", "mixed"]:
            for side in [-1, 1]:
                t, _, small, _ = far[seed, side * 11.0, 24]
                _, _, large, target = far[seed, side * 14.0, 24]
                slope = (large - small) / 3
                w.writerows(zip([seed] * len(t), [side] * len(t), t, small, large,
                                slope, target, slope - target))


if __name__ == "__main__":
    main()
