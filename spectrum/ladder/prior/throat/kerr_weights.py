"""Extremal Kerr synchronous angular eigenvalues, two independent discretizations.

Run at the project root with Python 3.12: python work/throat/kerr_weights.py
No downloads or file output. The only dependencies are NumPy and SciPy.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import numpy as np
from scipy.linalg import eigh, eigvals


def angular_matrix(s, m, c, lmax):
    """Project the angular equation on orthonormal spin-weighted harmonics."""
    lmin = max(abs(m), abs(s))
    ls = np.arange(lmin, lmax + 2, dtype=float)
    diagonal = np.divide(-m * s, ls * (ls + 1), out=np.zeros_like(ls), where=ls != 0)
    upper_l = ls[1:]
    upper = np.sqrt((upper_l**2 - m**2) * (upper_l**2 - s**2)) / (
        upper_l * np.sqrt(4 * upper_l**2 - 1)
    )
    cos_theta = np.diag(diagonal) + np.diag(upper, 1) + np.diag(upper, -1)
    # Keeping one extra row gives the exact projected cos(theta)^2.
    matrix = np.diag(ls * (ls + 1) - s * (s + 1)) + 2 * c * s * cos_theta
    matrix -= c**2 * (cos_theta @ cos_theta)
    return matrix[:-1, :-1]


def spherical_basis(s, m, c, lmax):
    return eigh(angular_matrix(s, m, c, lmax), eigvals_only=True)


def angular_collocation(s, m, c, count):
    """Chebyshev differentiation after stripping the two pole factors analytically."""
    u = np.cos(np.pi * np.arange(count) / (count - 1))
    barycentric = (-1.0) ** np.arange(count)
    barycentric[[0, -1]] *= 0.5
    diff = u[:, None] - u[None, :]
    np.fill_diagonal(diff, 1)
    derivative = barycentric[None, :] / barycentric[:, None] / diff
    np.fill_diagonal(derivative, 0)
    derivative -= np.diag(derivative.sum(axis=1))
    alpha, beta = abs(m + s), abs(m - s)
    base = max(abs(m), abs(s))
    matrix = -(1 - u**2)[:, None] * (derivative @ derivative)
    matrix -= (beta - alpha - (alpha + beta + 2) * u)[:, None] * derivative
    matrix += np.diag(base * (base + 1) - s * (s + 1) + 2 * c * s * u - c**2 * u**2)
    spectrum = eigvals(matrix)
    if np.max(abs(spectrum.imag)) > 1e-7:
        raise ArithmeticError("Unexpected complex eigenvalue in collocation calculation")
    return np.sort(spectrum.real)


def conformal_weight(s, m, angular_eigenvalue):
    discriminant = (s + 0.5) ** 2 + angular_eigenvalue - 7 * m**2 / 4
    return 0.5 + np.sqrt(complex(discriminant))


def main():
    ls_max = 8
    spin = -2
    error_cutoff = error_method = error_spin = error_sign = error_mzero = 0.0
    rows = {}
    for m in range(ls_max + 1):
        start = max(abs(spin), m)
        sample = slice(0, ls_max - start + 1)
        c = m / 2
        base = spherical_basis(spin, m, c, 36)[sample]
        larger = spherical_basis(spin, m, c, 52)[sample]
        collocated = angular_collocation(spin, m, c, 32)[sample]
        other_spin = spherical_basis(-spin, m, c, 36)[sample]
        other_m = spherical_basis(spin, -m, -c, 36)[sample]
        error_cutoff = max(error_cutoff, max(abs(base - larger)))
        error_method = max(error_method, max(abs(base - collocated)))
        error_spin = max(error_spin, max(abs(base + 2 * spin - other_spin)))
        error_sign = max(error_sign, max(abs(base - other_m)))
        for ell in range(start, ls_max + 1):
            eigen = base[ell - start]
            h = conformal_weight(spin, m, eigen)
            rows[ell, m] = (eigen, h)
            if m == 0:
                error_mzero = max(error_mzero, abs(h - (ell + 1)))

    print("ell m  A_{-2,ell,m}(m/2)        Re(h)        Im(h)")
    for (ell, m), (eigen, h) in sorted(rows.items()):
        if ell <= 4 or (ell, m) in [(5, 4), (6, 4), (6, 6)]:
            print(f"{ell:3d} {m:1d} {eigen:20.12f} {h.real:12.8f} {h.imag:12.8f}")
    print(f"all 2 <= ell <= {ls_max}, 0 <= m <= ell: {len(rows)} modes")
    print(f"maximum A changes, lmax=36 vs 52: {error_cutoff:.3e}")
    print(f"maximum A difference, spherical vs collocation: {error_method:.3e}")
    print(f"maximum spin-reflection A residual: {error_spin:.3e}")
    print(f"maximum azimuth-reflection A residual: {error_sign:.3e}")
    print(f"maximum m=0 weight error: {error_mzero:.3e}")
    assert max(error_cutoff, error_method, error_spin, error_sign, error_mzero) < 1e-9

    real_nonaxis = [(abs(h.real - round(h.real)), ell, m, h.real)
                    for (ell, m), (_, h) in rows.items() if m and h.imag == 0]
    principal_count = sum(h.imag != 0 for _, h in rows.values())
    nearest = min(real_nonaxis)
    print(f"principal modes: {principal_count}; nonaxisymmetric real weights: {len(real_nonaxis)}")
    print(f"closest real nonaxisymmetric weight to an integer: {nearest}")

    w22, w44 = rows[2, 2][1] - 1, rows[4, 4][1] - 1
    pair = w22 + w22.conjugate()
    print(f"w22+w22 - w44: {2*w22-w44:.9f}")
    print(f"w22+w22* = {pair:.9f}, w22+w22*+w30 - w20 = {pair+3-2:.9f}")
    print(f"principal pair absolute double-frequency mismatch: {abs(2*w22-w44):.9f}")


if __name__ == "__main__":
    main()
