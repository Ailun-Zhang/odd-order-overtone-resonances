"""Independent second-order characteristic evolution in physical null coordinates."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv

import numpy as np
from scipy.special import roots_legendre

from retarded import ROOT, V0, kernel_interpolant, convolution, linear_fields


UG, WG = roots_legendre(6)
U_START = -np.log(2)


def initial_crossing(null_coord):
    with np.errstate(divide="ignore"):
        return -np.log(-2 * np.expm1(-np.maximum(null_coord - U_START, 0)))


def source(u, v, mixed):
    x = (v - u) / 2
    tau = (u + v) / 2 - np.logaddexp(x, -x) + np.log(2)
    y = np.tanh(x)
    f, ft, fy = linear_fields(np.maximum(0, tau), y, mixed)
    return f * ft * (fy / np.cosh(x)**2 - y * ft)


def cut_cell_average(u, v, du, dv, mixed):
    # Integrate the physical step in the source where a diamond is crossed
    # by tau=0. The characteristic boundaries and the initial slice are exact.
    ul, uh = u - du / 2, u + du / 2
    vl, vh = v - dv / 2, v + dv / 2
    split = np.clip(initial_crossing(vl), ul, uh)
    first = np.clip(initial_crossing(vh), ul, uh)
    avg = np.zeros_like(u)
    for low, high, partial in [(first, split, True), (split, uh, False)]:
        dx = (high - low)[:, None] / 2
        ui = low[:, None] + (1 + UG) * dx
        bottom = np.clip(initial_crossing(ui), vl[:, None], vh[:, None]) if partial else vl[:, None]
        dy = (vh[:, None] - bottom) / 2
        vi = bottom[:, :, None] + dy[:, :, None] * (1 + UG)
        values = source(ui[:, :, None], vi, mixed)
        avg += np.sum(dx * WG * dy * (values @ WG), axis=1) / (du * dv)
    return avg


def evolve(tau_obs, x_obs, step, mixed):
    h_obs = np.logaddexp(x_obs, -x_obs) - np.log(2)
    u_min = -np.log(2)
    u_obs = tau_obs + h_obs - x_obs
    v_obs = tau_obs + h_obs + x_obs
    nu, nv = (int(np.ceil((b - u_min) / step)) for b in (u_obs, v_obs))
    du, dv = (u_obs - u_min) / nu, (v_obs - u_min) / nv
    field = np.zeros((nu + 1, nv + 1))
    for diagonal in range(2, nu + nv + 1):
        i = np.arange(max(1, diagonal - nv), min(nu, diagonal - 1) + 1)
        j = diagonal - i
        u = u_min + (i - 0.5) * du
        v = u_min + (j - 0.5) * dv
        x = (v - u) / 2
        p = 1 / np.cosh(x)**2
        force = np.where(v > initial_crossing(u), source(u, v, mixed), 0.0)
        cut = ((v + dv / 2 > initial_crossing(u + du / 2)) &
               (v - dv / 2 <= initial_crossing(u - du / 2)))
        if np.any(cut):
            force[cut] = cut_cell_average(u[cut], v[cut], du, dv, mixed)
        ew = field[i - 1, j] + field[i, j - 1]
        field[i, j] = ew - field[i - 1, j - 1] + du * dv / 4 * (force - V0 * p * ew / 2)
    return field[-1, -1], du, dv


def main():
    kernel = kernel_interpolant(10)
    with (ROOT / "data/derivative_characteristic.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["seed", "tau", "x", "requested_step", "du", "dv", "psi3_diamond",
                    "psi3_retarded", "abs_error", "order_from_previous"])
        for tau, x in [(4.0, 2.0), (7.0, -4.0)]:
            reference = convolution(np.array([tau]), x, 24, kernel)
            for seed, j in [("localized", 0), ("mixed", 1)]:
                last_err = None
                for step in [0.08, 0.04, 0.02, 0.01]:
                    value, du, dv = evolve(tau, x, step, bool(j))
                    err = abs(value - reference[j, 0])
                    rate = "" if last_err is None else np.log2(last_err / err)
                    w.writerow([seed, tau, x, step, du, dv, value, reference[j, 0], err, rate])
                    last_err = err


if __name__ == "__main__":
    main()
