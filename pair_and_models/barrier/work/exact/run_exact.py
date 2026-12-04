"""Exact PT test. Rebuild from the project root with python work/exact/run_exact.py."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
R = 2.1
V0 = R**2 + 0.25
DT_OUT = 0.04
TIMES = np.arange(301) * DT_OUT
WINDOWS = [(3.5, 8.5), (4.0, 9.0), (4.5, 9.5)]
PRIMARY = WINDOWS[1]
RESOLUTIONS = [(8, 0.04), (10, 0.02), (12, 0.01), (16, 0.005)]
FIELDS = ["psi1", "cube_even", "cube_odd", "quad_even", "quad_odd",
          "quad_even_cascade3", "quad_odd_cascade3"]
CASES = FIELDS[1:5]
B = 0.12 - 0.06j


def exponent(n):
    return -(n + 0.5) - 1j * R


def free_amplitude(value, velocity, s):
    """Return A given value=A+A*, velocity=s*A+s* A*."""
    return (velocity - s.conjugate() * value) / (s - s.conjugate())


s0, s1, s2 = [exponent(n) for n in range(3)]
A2 = free_amplitude(-1, 0, s2)
Q2_CONSTANT = 2 / ((s2 + 0.5)**2 + R**2)
A = free_amplitude(1 - 2 * (A2 * Q2_CONSTANT).real,
                   -2 * (s2 * A2 * Q2_CONSTANT).real, s0)
N_ODD = 3 * abs(A)**2 * A / (-2j * R)


def linear_initial(y, seed):
    if seed == "localized":
        return 1-y**2, np.zeros_like(y)
    return 2 * (A+B*y).real, 2 * (s0*A+s1*B*y).real


def chebyshev(n):
    y = np.cos(np.pi * np.arange(n + 1) / n)
    weights = (-1.)**np.arange(n + 1)
    weights[[0, -1]] *= 2
    differences = y[:, None] - y[None, :]
    np.fill_diagonal(differences, 1)
    d = weights[:, None] / weights[None, :] / differences
    np.fill_diagonal(d, 0)
    np.fill_diagonal(d, -d.sum(axis=1))
    return y, d


def collocate(n, dt, seed):
    """Seven fields on the two Chebyshev-Lobatto endpoints and their interior."""
    y, dy = chebyshev(n)
    lap = (1 - y*y)[:, None] * (dy @ dy) - 2*y[:, None]*dy - V0*np.eye(n+1)
    drag = -2*y[:, None]*dy - np.eye(n+1)
    state = np.zeros((2, len(FIELDS), n+1))
    state[:, 0] = linear_initial(y, seed)

    def rhs(z):
        u, v = z
        acc = u @ lap.T + v @ drag.T
        u2 = u[0]*u[0]
        u3 = u2*u[0]
        acc[1] += u3
        acc[2] += y*u3
        acc[3] += u2
        acc[4] += y*u2
        acc[5] += 2*u[0]*u[3]
        acc[6] += 2*y*u[0]*u[4]
        return np.stack((v, acc))

    output = np.empty((len(TIMES), len(FIELDS), 2))
    steps = round(DT_OUT/dt)
    assert abs(steps*dt - DT_OUT) < 1e-14
    output[0] = state[0][:, [0, -1]]
    for i in range(1, len(output)):
        for _ in range(steps):
            k1 = rhs(state)
            k2 = rhs(state + 0.5*dt*k1)
            k3 = rhs(state + 0.5*dt*k2)
            k4 = rhs(state + dt*k3)
            state += dt*(k1 + 2*k2 + 2*k3 + k4) / 6
        output[i] = state[0][:, [0, -1]]
    return output


def polynomial_reference(seed):
    """Independent monomial coefficient evolution with adaptive DOP853."""
    p = 9  # degree eight is sufficient for the quadratic cascade
    state = np.zeros((2, len(FIELDS), p))
    if seed == "localized":
        state[0, 0, [0, 2]] = [1., -1.]
    else:
        state[0, 0, :2] = 2*np.real([A, B])
        state[1, 0, :2] = 2*np.real([s0*A, s1*B])
    k = np.arange(p)
    shape = state.shape

    def product(a, b):
        return np.convolve(a, b)[:p]

    def rhs(_t, flat):
        u, v = flat.reshape(shape)
        acc = -(k*(k+1)+V0)*u - (2*k+1)*v
        acc[:, :-2] += k[2:]*(k[2:]-1)*u[:, 2:]
        square = product(u[0], u[0])
        cube = product(u[0], square)
        acc[1] += cube
        acc[2, 1:] += cube[:-1]
        acc[3] += square
        acc[4, 1:] += square[:-1]
        acc[5] += 2*product(u[0], u[3])
        acc[6, 1:] += 2*product(u[0], u[4])[:-1]
        return np.stack((v, acc)).ravel()

    result = solve_ivp(rhs, (0., TIMES[-1]), state.ravel(), t_eval=TIMES,
                       method="DOP853", rtol=2e-13, atol=2e-16, max_step=0.04)
    assert result.success
    u = result.y.T.reshape((-1,) + shape)[:, 0]
    return np.stack((u.sum(axis=-1), u @ ((-1.)**k)), axis=-1)


def fit_terms(case, seed, max_damping):
    """Retain the leading ringdown and first faster nuisance tones."""
    odd = int(case.endswith("odd"))
    cubic = case.startswith("cube")
    stride = 2 if seed == "localized" else 1
    terms = set()
    source_order = 3 if cubic else 2
    # Homogeneous parity for a localized even first-order field; mixed seed
    # populates both parity sectors. Keep QNMs through first prompt corrections.
    for n in range(5):
        if n > stride*source_order + odd:
            continue
        if seed == "localized" and n % 2 != odd:
            continue
        terms.add((n+0.5, 1, False))
    # Include a free ordinary n=1 amplitude in every null test.
    terms.add((1.5, 1, False))
    # Cubic direct tones have |Re omega|=R,3R. Quadratics have 0,2R.
    for m in range(source_order + 1):
        damping = 0.5*source_order + stride*m
        if damping > 4.5:
            break
        for multiple in ((1, 3) if cubic else (0, 2)):
            terms.add((damping, multiple, False))
        if cubic and odd and m:
            terms.add((damping, 1, True))
    return sorted(term for term in terms if term[0] <= max_damping)


def design(times, origin, terms):
    local = times - origin
    columns = []
    for damping, multiple, secular in terms:
        tone = np.exp((-damping-1j*R*multiple)*local)
        if secular:
            tone = local*tone
        if multiple == 0:
            columns.append(tone.real)
        else:
            columns.extend((2*tone.real, -2*tone.imag))
    return np.column_stack(columns)


def fit(wave, case, seed, window, include_secular, max_damping):
    start, stop = window
    use = (TIMES >= start - 1e-10) & (TIMES <= stop + 1e-10)
    terms = fit_terms(case, seed, max_damping)
    tag = (1.5, 1, True)
    if include_secular:
        terms.append(tag)
    mat = design(TIMES[use], start, terms)
    scale = np.linalg.norm(mat, axis=0)
    coeff, _, rank, singular = np.linalg.lstsq(mat / scale, wave[use], rcond=None)
    if rank != mat.shape[1]:
        raise ArithmeticError(f"Rank {rank}/{mat.shape[1]} with {terms}")
    coeff /= scale
    model = mat @ coeff
    rms = np.sqrt(np.mean((wave[use] - model)**2))
    rel = rms / np.sqrt(np.mean(wave[use]**2))
    n = (coeff[-2] + 1j*coeff[-1]) * np.exp(-s1*start) if include_secular else 0j
    output = np.full(len(wave), np.nan)
    output[use] = model
    return n, rms, rel, singular[0]/singular[-1], output


def write_csv(name, rows):
    with (DATA/name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("" if isinstance(val, float) and np.isnan(val)
                                   else val) for key, val in row.items()})


def summaries(fits):
    by_key = {
        (r["seed"], r["case"], r["side"], r["basis"], r["degree"], r["start"]): r
        for r in fits
    }
    rows = []
    for r in fits:
        if not (r["degree"] == 16 and r["basis"] == "leading" and r["start"] == PRIMARY[0]):
            continue
        key = (r["seed"], r["case"], r["side"])

        def amplitude(basis, degree, start):
            row = by_key[key + (basis, degree, start)]
            return complex(row["N_re"], row["N_im"])

        central = amplitude("leading", 16, PRIMARY[0])
        extended = amplitude("extended", 16, PRIMARY[0])
        resolution = abs(central - amplitude("leading", 12, PRIMARY[0]))
        window = max(abs(central - amplitude("leading", 16, start)) for start, _ in WINDOWS)
        rows.append(dict(seed=r["seed"], case=r["case"], side=r["side"],
                         N_pred_re=r["N_pred_re"], N_pred_im=r["N_pred_im"],
                         N_fit_re=central.real, N_fit_im=central.imag,
                         resolution_delta=resolution, window_delta=window,
                         N_extended_re=extended.real, N_extended_im=extended.imag,
                         basis_delta=abs(central-extended),
                         rel_rms_without=r["relative_rms_without"],
                         rel_rms_with=r["relative_rms_with"],
                         cond_with=r["condition_with_unit_columns"]))
    return rows


def main():
    DATA.mkdir(exist_ok=True)
    diagnostics, convergence, samples = [], [], []
    for seed in ("localized", "mixed"):
        reference = polynomial_reference(seed)
        for degree, dt in RESOLUTIONS:
            waves = collocate(degree, dt, seed)
            if not np.isfinite(waves).all():
                raise ArithmeticError(f"Nonfinite wave at degree {degree}, dt={dt}")
            for col, field in enumerate(FIELDS):
                error = np.abs(waves[:, col] - reference[:, col]).max()
                convergence.append(dict(seed=seed, study="time_and_space", field=field,
                                        degree=degree, dt=dt, max_error=error,
                                        relative_max_error=error/np.abs(reference[:, col]).max()))
            for side, sign in enumerate((+1, -1)):
                models = {}
                for case in CASES:
                    wave = waves[:, FIELDS.index(case), side]
                    n_pred = sign*N_ODD if case == "cube_odd" else 0j
                    for basis, max_damping in (("leading", 2.5), ("extended", 3.5)):
                        for start, stop in WINDOWS:
                            record = dict(seed=seed, case=case, side=sign,
                                          degree=degree, dt=dt, start=start, stop=stop,
                                          basis=basis, max_damping=max_damping,
                                          N_pred_re=n_pred.real, N_pred_im=n_pred.imag)
                            for include in (False, True):
                                tag = "with" if include else "without"
                                n, rms, rel, cond, model = fit(
                                    wave, case, seed, (start, stop), include, max_damping)
                                record[f"rms_{tag}"] = rms
                                record[f"relative_rms_{tag}"] = rel
                                record[f"condition_{tag}_unit_columns"] = cond
                                if include:
                                    record.update(N_re=n.real, N_im=n.imag,
                                                  N_abs_error=abs(n-n_pred))
                                if (start, stop) == PRIMARY and basis == "leading":
                                    models[f"{case}_model_{tag}"] = model
                            diagnostics.append(record)
                if (degree, dt) == RESOLUTIONS[-1]:
                    for i, t in enumerate(TIMES):
                        row = dict(seed=seed, side=sign, tau=t,
                                   psi1_fundamental=2*(A*np.exp(s0*t)).real,
                                   cube_odd_predicted_secular=2*sign*t*(N_ODD*np.exp(s1*t)).real)
                        row.update({key: waves[i, j, side] for j, key in enumerate(FIELDS)})
                        row.update({key: vals[i] for key, vals in models.items()})
                        samples.append(row)
        # Hold dt fixed and underresolve the polynomial before the exact threshold.
        for degree in (4, 6, 8, 12):
            dt = 0.005
            waves = collocate(degree, dt, seed)
            for col, field in enumerate(FIELDS):
                error = np.abs(waves[:, col] - reference[:, col]).max()
                convergence.append(dict(seed=seed, study="space_at_fixed_dt", field=field,
                                        degree=degree, dt=dt, max_error=error,
                                        relative_max_error=error/np.abs(reference[:, col]).max()))
    write_csv("exact_waveforms.csv", samples)
    write_csv("exact_fits.csv", diagnostics)
    write_csv("exact_coefficients.csv", summaries(diagnostics))
    write_csv("exact_convergence.csv", convergence)
    print(f"A={A}, B={B}, N_odd_right={N_ODD}.")
    for row in diagnostics:
        if (row["degree"] == RESOLUTIONS[-1][0] and row["start"] == PRIMARY[0]
                and row["basis"] == "leading"):
            print(row["seed"], row["case"], row["side"],
                  f"N={complex(row['N_re'], row['N_im']):+.9f}",
                  f"|difference|={row['N_abs_error']:.2g}",
                  f"relative residual without/with: {row['relative_rms_without']:.2g},"
                  f"{row['relative_rms_with']:.2g}")


if __name__ == "__main__":
    main()
