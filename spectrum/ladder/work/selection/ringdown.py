"""Kerr pole separations and idealized modal overlaps. Run with Python 3.12.

The three-term radial recurrence is Cook & Zalutskiy, PRD 90, 124021,
in the convention tabulated in qnm.readthedocs.io/en/latest/_modules/qnm/radial.html.
The angular operator is projected on spin-weighted spherical harmonics.
All frequencies are M*omega, with time convention exp(-i omega t).
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import argparse
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import eigvals
from scipy.optimize import root


@lru_cache
def angular_basis(m, size):
    s = -2
    ell = np.arange(max(abs(m), abs(s)), max(abs(m), abs(s)) + size + 1)
    upper = ell[1:]
    off = np.sqrt((upper**2 - m**2) * (upper**2 - s**2) / (4 * upper**2 - 1)) / upper
    cosine = np.diag(-m * s / (ell * (ell + 1))) + np.diag(off, 1) + np.diag(off, -1)
    # Squaring before truncation includes the last off-diagonal path.
    return np.diag(ell[:-1] * (ell[:-1] + 1) - s * (s + 1)), cosine[:-1, :-1], (cosine @ cosine)[:-1, :-1]


def angular_eigenvalue(m, c, size, ell=None):
    spherical, cosine, cosine2 = angular_basis(m, size)
    values = eigvals(spherical - 4 * c * cosine - c**2 * cosine2, check_finite=False)
    # The lowest branch is sufficient for the equatorial catalog. The
    # supplementary check also uses isolated higher eigenvalues at small a*omega.
    if ell is None:
        return values[np.argmin(values.real)]
    index = ell - max(2, abs(m))
    if not 0 <= index < size:
        raise ValueError((ell, m, size))
    return values[np.argsort(values.real)[index]]


def radial_residual(omega, spin, m, overtone, depth, size, ell=None):
    s = -2
    gap = np.sqrt((1 - spin) * (1 + spin))
    outer, inner = 1 + gap, 1 - gap
    xi = -s - 1j * (2 * omega * outer - m * spin) / (2 * gap)
    eta = -1j * (2 * omega * inner - m * spin) / (2 * gap)
    p = 1j * omega * gap
    alpha = 1 + 2 * s + xi + eta - 2j * omega
    gamma, delta = 1 + s + 2 * eta, 1 + s + 2 * xi
    half_sum = (gamma + delta) / 2
    sigma = (angular_eigenvalue(m, spin * omega, size, ell) + (spin**2 - 8) * omega**2
             + p * (2 * alpha + gamma - delta) + (1 + s - half_sum) * (s + half_sum))
    d1 = 4 * p - 2 * alpha + gamma - delta - 2
    d2 = 2 * alpha - gamma + 2
    d3 = alpha * (4 * p - delta) - sigma
    d4 = alpha * (alpha - gamma + 1)
    n = np.arange(depth + 1)
    a_n = (n + 1) * (n + delta)
    b_n = -2 * n**2 + (d1 + 2) * n + d3
    c_n = n**2 + (d2 - 3) * n + d4 - d2 + 2
    left = 0j
    for j in range(overtone):
        left = a_n[j] / (b_n[j] - c_n[j] * left)
    right = 1 + 0j
    for j in range(depth, overtone, -1):
        right = c_n[j] / (b_n[j] - a_n[j] * right)
    return b_n[overtone] - c_n[overtone] * left - a_n[overtone] * right


def frequency(spin, m, overtone, seed, depth, size, ell=None):
    def real_system(point):
        residual = radial_residual(complex(*point), spin, m, overtone, depth, size, ell)
        return [residual.real, residual.imag]

    result = root(real_system, [seed.real, seed.imag], tol=2e-12)
    omega = complex(*result.x)
    assert abs(radial_residual(omega, spin, m, overtone, depth, size, ell)) < 5e-8, result
    return omega


def projected_fraction(omega, reference):
    """Fraction of the norm of a complex damped sinusoid left after fitting another."""
    return abs(omega - reference) / np.hypot(omega.real - reference.real, omega.imag + reference.imag)


def plot_separations(samples):
    """Draw the two calculated detunings in units of the relevant daughter damping."""
    folder = Path(__file__).resolve().parent
    os.environ.setdefault("MPLCONFIGDIR", str(folder / ".continuity" / "mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedFormatter, FixedLocator

    spins, quadratic, cubic = np.array(samples).T
    fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    ax.loglog(1-spins, quadratic, color="#007566", linewidth=2, marker="o", markersize=3,
              label=r"$2\omega_{220}$ against $\omega_{440}$")
    ax.loglog(1-spins, cubic, color="#9e4426", linewidth=2, marker="s", markersize=3,
              label=r"$2\omega_{220}-\omega_{220}^{*}$ against $\omega_{221}$")
    ax.axhline(1, color="#63666a", linewidth=1, linestyle="--", zorder=0)
    ax.text(.000135, .84, "one half-width", ha="right", va="top", fontsize=9, color="#484b4e")
    ax.set_xlim(1.15, 0.000081)
    ax.set_ylim(9e-6, 5)
    spin_ticks = [0, .9, .99, .999, .9999]
    ax.xaxis.set_major_locator(FixedLocator([1-s for s in spin_ticks]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0", "0.9", "0.99", "0.999", "0.9999"]))
    ax.set_xlabel(r"Dimensionless spin $\chi$  (logarithmic spacing in $1-\chi$)")
    ax.set_ylabel(r"Complex pole gap / daughter half-width")
    ax.grid(axis="y", color="#e2e3e2", linewidth=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", frameon=False, fontsize=10)
    fig.savefig(folder / "ringdown_detuning.png", dpi=170)
    plt.close(fig)


def main(make_plot=False):
    # Start from known Schwarzschild fundamental and overtone branches, then continue in spin.
    seeds = {(2, 0): 0.374 - 0.089j, (2, 1): 0.347 - 0.274j, (4, 0): 0.809 - 0.094j}
    report_spins = {0, 0.7, 0.9, 0.99, 0.998, 0.9999}
    track = [0, 0.2, 0.4, 0.55, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.985,
             0.99, 0.993, 0.995, 0.997, 0.998, 0.9985, 0.999, 0.9993, 0.9995,
             0.9997, 0.9998, 0.9999]
    print("chi kappa | omega220 omega221 omega440 | quad_gap/kappa cubic_gap/kappa cubic_orth | refinement")
    samples = []
    for spin in track:
        kappa = np.sqrt(1 - spin**2) / (2 * (1 + np.sqrt(1 - spin**2)))
        previous = seeds
        seeds = {}
        max_change = 0.
        for mode in previous:
            m, overtone = mode
            guess = previous[mode]
            if spin >= 0.97:
                delta = np.sqrt(7 * m**2 / 4 - (0.25 + 2) - angular_eigenvalue(m, m / 2, 16).real)
                guess = m / 2 - kappa * (delta + 1j * (overtone + 0.5))
            depth = int(max(400, 18 / kappa))
            omega = frequency(spin, m, overtone, guess, depth, 16)
            if spin in report_spins:
                refined = frequency(spin, m, overtone, omega, 2 * depth, 22)
                max_change = max(max_change, abs(refined - omega))
                omega = refined
            seeds[mode] = omega
        w0, w1, w4 = seeds[2, 0], seeds[2, 1], seeds[4, 0]
        assert w1.imag < 1.8 * w0.imag and all(w.imag < 0 for w in seeds.values())
        cubic = 2 * w0 - w0.conjugate()
        samples.append((spin, abs(2*w0-w4)/abs(w4.imag), abs(cubic-w1)/abs(w1.imag)))
        if spin in report_spins:
            assert max_change < 3e-8, (spin, max_change)
            print(f"{spin:.4f} {kappa:.7f}", *(f"{w:.8f}" for w in (w0, w1, w4)),
                  f"{abs(2*w0-w4)/kappa:.7g} {abs(cubic-w1)/kappa:.7g}",
                  f"{projected_fraction(cubic,w1):.7g} {max_change:.2g}")
            if spin == 0:
                assert abs(w0 - (0.373671684418 - 0.088962315689j)) < 1e-9
                assert abs(w1 - (0.346710996879 - 0.273914875291j)) < 1e-9
    if make_plot:
        plot_separations(samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="also rebuild work/ringdown_detuning.png")
    main(parser.parse_args().plot)
