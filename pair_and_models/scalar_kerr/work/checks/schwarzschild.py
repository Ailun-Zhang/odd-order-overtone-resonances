'Independent 2M=1 Schwarzschild time evolution, plus barrier calibration runs.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path

import numpy as np
from numpy.polynomial import Chebyshev
from scipy import linalg, special
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
BARRIER_DIR = (_RELEASE_ROOT / 'pair_and_models/barrier') / "data"
DATA = ROOT / "data"


def read_rows(name):
    with (BARRIER_DIR / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def emit(name, rows):
    with (DATA / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def localized_profile(z):
    # F/P, for the old sign convention d_t^2 - d_r*^2 + V. 2M=1.
    z_peak = 24 / (15 + np.sqrt(417))
    rstar = lambda zz: 1 / zz + np.log1p(-zz) - np.log(zz)
    peak = rstar(z_peak)
    out = np.zeros_like(z)
    interior = (z > 0) & (z < 1)
    xi = (rstar(z[interior]) - peak) / 2
    decay = np.exp(-2 * abs(xi))
    out[interior] = (
        4 * np.tanh(xi) * decay / (1 + decay)**2
        / (z[interior]**2 * (1 - z[interior]))
    )
    out[z == 1] = -4 * np.exp(1 - peak)
    return out


def archived_values():
    finite = {
        str(int(float(r["tortoise_x"]))): complex(float(r["N_re"]), float(r["N_im"]))
        for r in read_rows("schw_observer_fits.csv")
        if r["channel"] == "odd" and r["nuisance"] == "primary"
        and r["waveform"] == "full_real" and float(r["dx"]) == .01
        and (float(r["start"]), float(r["stop"])) == (6, 20)
    }
    for r in read_rows("schw_scri_fits.csv"):
        if float(r["lo"]) == 6 and int(r["tail_terms"]) == 4:
            finite[r["site"]] = complex(float(r["N_fit_re"]), float(r["N_fit_im"]))
    projected = next(r for r in read_rows("schw_projected_evolutions.csv")
                     if r["site"] == "infinity" and float(r["d"]) == 0)
    return finite, complex(float(projected["N_projected_re"]), float(projected["N_projected_im"]))


def differentiation(degree):
    # Evaluate differentiated polynomial basis at the Lobatto points. z=0 is scri.
    z = (1 - np.cos(np.arange(degree + 1) * np.pi / degree)) / 2
    basis = [Chebyshev.basis(j, domain=[0, 1]) for j in range(degree + 1)]
    mats = [np.column_stack([p.deriv(k)(z) for p in basis]) for k in (0, 1, 2)]
    first, second = [linalg.solve(mats[0].T, a.T).T for a in mats[1:]]
    return z, mats[0], first, second


def calculate(degree, td_samples):
    z, values, first, second = differentiation(degree)
    size = len(z)
    mass = 4 * (1 + z)
    damping = -2 * (1 - 2*z**2)[:, None] * first + np.diag(4*z)
    stiffness = (-((1-z)*z**2)[:, None] * second
                 - (2*z-3*z**2)[:, None] * first + np.diag(6 + z))
    zero = np.zeros((size, size))
    gen = np.block([[zero, np.eye(size)], [-stiffness/mass[:, None], -damping/mass[:, None]]])
    roots, left, right = linalg.eig(gen, left=True, right=True)
    i0, i1 = [np.argmin(abs(roots - seed)) for seed in (-.19-.97j, -.59-.93j)]
    parent = right[:size, i0] / right[0, i0]
    s0, s1 = roots[[i0, i1]]
    sc = 2*s0 + s0.conjugate()
    overtone = right[:, i1] / right[0, i1]
    dual = left[:, i1].conjugate()
    dual /= dual @ overtone

    old = 3*(15/(28*np.pi))*.5**3 * localized_profile(z)*abs(parent)**2*parent
    new = -3*(5/(14*np.pi)) * abs(parent)**2*parent
    physical_matrix = stiffness + sc*damping + sc**2*np.diag(mass)
    q = linalg.solve(physical_matrix, old)
    coef = linalg.solve(values, q)
    polynomial = Chebyshev(coef, domain=[0, 1])
    old_measured, projected_reference = archived_values()
    results = []

    def record(model, observer, quantity, calc, prior=None):
        results.append(dict(degree=degree, model=model, observer=observer,
                            units="2M=1", quantity=quantity, re=calc.real, im=calc.imag,
                            reference_re=prior.real if prior is not None else "",
                            reference_im=prior.imag if prior is not None else "",
                            relative_error=abs(calc-prior)/abs(prior) if prior is not None else ""))

    for name, zj in [("-8", 1/(1+special.wrightomega(-9))),
                     ("8", 1/(1+special.wrightomega(7))), ("infinity", 0), ("horizon", 1)]:
        record("barrier_localized_Y20", name, "Keff_FD", (sc-s1)*polynomial(zj), old_measured[name])
    times = np.linspace(0, 12, 61)
    for model, source, ref in [("barrier_localized_Y20", old, projected_reference),
                               ("physical_cubic_Y22", new, None)]:
        inhom = np.r_[np.zeros(size), source / mass]
        spectral = dual @ inhom
        record(model, "infinity", "Kpole_projector", spectral, ref)
        if model == "physical_cubic_Y22":
            record(model, "infinity", "Keff_FD", (sc-s1)*linalg.solve(physical_matrix, new)[0])
        solution = solve_ivp(lambda t, v: gen @ v + inhom*np.exp(s1*t), (0, times[-1]),
                             np.zeros(2*size, complex), t_eval=times, method="DOP853",
                             rtol=2e-12, atol=2e-14)
        if not solution.success:
            raise RuntimeError(solution.message)
        projection = dual @ solution.y
        template = times*np.exp(s1*times)
        k = np.vdot(template, projection) / np.vdot(template, template)
        record(model, "infinity", "Kpole_TD_fit", k, ref if ref is not None else spectral)
        if degree == 44:
            for t, raw, measured, expected in zip(times, solution.y[0], projection, spectral*template):
                td_samples.append(dict(model=model, time_2M=t, full_scri_re=raw.real, full_scri_im=raw.imag,
                                       projected_re=measured.real, projected_im=measured.imag,
                                       secular_law_re=expected.real, secular_law_im=expected.imag))
    return results


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        rows, waves = [], []
        for n in [32, 44, 52]:
            rows.extend(calculate(n, waves))
        emit("schwarzschild_calibration.csv", rows)
        emit("schwarzschild_time_check.csv", waves)
        for r in rows:
            if r["degree"] == 52:
                print(r["model"], r["observer"], r["quantity"], r["re"], r["im"], r["relative_error"])
