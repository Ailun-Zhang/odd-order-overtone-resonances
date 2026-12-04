"""Causal Pöschl–Teller time evolution for the bare derivative vertex.

All output files go under data/. Integrate the exact retarded kernel against
the real source at earlier times. No quasinormal expansion is used for psi3.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from pathlib import Path
import argparse
import csv

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.special import expit, roots_legendre


ROOT = Path(__file__).resolve().parents[2]
R = 2.1
V0 = R**2 + 0.25
S0 = -0.5 - 1j * R
S1 = S0 - 1
S2 = S0 - 2
# y^2 coefficient of the solution with q(0,y) = 1-y^2, q_tau(0,y)=0.
C2 = -0.5 + 1j * (2.5 * -0.5 / R)
H2 = 2 * C2 / (S2**2 + S2 + V0)
ARE = 0.5 - H2.real
A = ARE + 1j * (-np.real(S2 * H2) + 0.5 * ARE) / R
B = 0.12 - 0.06j
N1 = -(S0**2 + 2 * abs(S0)**2) * abs(A)**2 * A / (2 * S1)


def linear_fields(tau, y, mixed):
    """Value, hyperboloidal velocity, and y derivative on the whole interval."""
    fund = A * np.exp(S0 * tau)
    if mixed:
        odd = B * np.exp(S1 * tau)
        return (2 * (fund + odd * y).real,
                2 * (S0 * fund + S1 * odd * y).real,
                2 * odd.real)
    n2time = np.exp(S2 * tau)
    n2term = n2time * (H2 + C2 * y**2)
    return (2 * (fund + n2term).real, 2 * (S0 * fund + S2 * n2term).real,
            4 * (n2time * C2).real * y)


def kernel_interpolant(qmax):
    """P_{-1/2+iR}(cosh q), regular at q=0; spline only accelerates evaluation."""
    q0 = 1.0e-5
    a2 = -V0 / 4
    a4 = V0 * (V0 + 2 / 3) / 64

    def ode(q, uv):
        return uv[1], -uv[1] / np.tanh(q) - V0 * uv[0]

    p0 = 1 + a2 * q0**2 + a4 * q0**4
    dp0 = 2 * a2 * q0 + 4 * a4 * q0**3
    grid = np.linspace(q0, qmax, int(np.ceil(qmax / 0.0006)) + 1)
    sol = solve_ivp(ode, [q0, qmax], [p0, dp0], method="DOP853",
                    t_eval=grid, rtol=2.3e-14, atol=2e-15)
    if not sol.success:
        raise RuntimeError(sol.message)
    return CubicSpline(np.r_[0.0, grid], np.r_[1.0, sol.y[0]],
                       bc_type=((1, 0.0), (1, sol.y[1, -1])))


def panel_nodes(lo, hi, width, order):
    """Composite Gauss–Legendre rule extending from scalar lo to scalar hi."""
    edges = np.linspace(lo, hi, max(1, int(np.ceil((hi - lo) / width))) + 1)
    xg, wg = roots_legendre(order)
    half = np.diff(edges) / 2
    nodes = (edges[:-1, None] + half[:, None] * (1 + xg)).ravel()
    return nodes, (half[:, None] * wg).ravel()


def convolution(times, radius, order, kernel):
    """Both seeds, with light cone of each observation bounded exactly."""
    pp = 2 * expit(2 * radius)
    mm = 2 * expit(-2 * radius)
    signals = np.zeros((2, len(times)))
    for k, tau in enumerate(times):
        if tau == 0:
            continue
        # The nearby null ray first crosses the outer wave zone in a time of
        # order exp(-2 |x|). A logarithmic delay coordinate resolves it.
        eps = np.exp(-2.0 * abs(radius))
        z, wz = panel_nodes(0.0, np.log1p(np.expm1(tau) / eps), 2.5, order)
        delay = np.log1p(eps * np.expm1(z))
        tp = tau - delay
        wt = wz * eps * np.exp(z - delay)
        e = np.exp(-delay)
        # x' endpoints related by null rays to the observer (tau,radius).
        # Compute them without rounding tanh(x') to 1 at large radius.
        one_minus_e = -np.expm1(-delay)
        xlo = 0.5 * (np.log(pp) - delay - np.log(mm + pp * one_minus_e))
        xhi = 0.5 * (np.log(pp + mm * one_minus_e) - np.log(mm) + delay)
        # Shared reference panels map each tau' row to its own x' interval.
        n_panel = max(1, int(np.ceil(np.max(xhi - xlo) / 2.0)))
        ref, wr = panel_nodes(0.0, float(n_panel), 1.0, order)
        scale = ((xhi - xlo) / n_panel)[:, None]
        xp = xlo[:, None] + scale * ref
        p = 2 * expit(2 * xp)
        m = 2 * expit(-2 * xp)
        yy = np.tanh(xp)
        # Z-1 = exp(delay) (y'-lower)(upper-y') / 2.
        arg = (p - (e * pp)[:, None]) * (m - (e * mm)[:, None]) / (4 * e[:, None])
        q = 2 * np.arcsinh(np.sqrt(np.maximum(arg, 0.0)))
        weights = 0.5 * wt[:, None] * scale * wr * kernel(q)
        for j in range(2):
            f, ft, fy = linear_fields(tp[:, None], yy, mixed=bool(j))
            source = f * ft * (p * m * fy - yy * ft)
            signals[j, k] = np.sum(weights * source)
    return signals


def slope(times, side, mixed):
    """Coefficient of |x| for the third-order radiation field, at fixed tau."""
    ans = np.zeros_like(times)
    for k, tau in enumerate(times):
        if tau:
            t, w = panel_nodes(0.0, tau, 2.0, 20)
            f, ft, _ = linear_fields(t, side, mixed)
            ans[k] = -0.5 * side * np.sum(w * f * ft**2)
    return ans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", nargs="+", type=int, default=[16, 20, 24])
    parser.add_argument("--radii", nargs="+", type=float,
                        default=[-8.0, -4.0, -2.0, 2.0, 4.0, 8.0])
    parser.add_argument("--maxt", type=float, default=13.0)
    parser.add_argument("--step", type=float, default=0.04)
    parser.add_argument("--output", default="derivative_quadrature.csv")
    args = parser.parse_args()
    times = np.arange(round(args.maxt / args.step) + 1) * args.step
    kernel = kernel_interpolant(args.maxt + 2)
    with (ROOT / "data" / args.output).open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["order", "seed", "x", "tau", "psi1", "psi3", "scri_radial_slope"])
        for radius in args.radii:
            for order in args.orders:
                values = convolution(times, radius, order, kernel)
                for j, seed in enumerate(("localized", "mixed")):
                    f, *_ = linear_fields(times, np.tanh(radius), mixed=bool(j))
                    g = slope(times, np.sign(radius), mixed=bool(j))
                    w.writerows(zip([order] * len(times), [seed] * len(times),
                                    [radius] * len(times), times, f, values[j], g))
                stream.flush()
    print("A, N coefficient for y=1", A, N1)


if __name__ == "__main__":
    main()
