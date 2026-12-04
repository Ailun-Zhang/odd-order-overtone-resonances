"""Finite-spin gravitational QNM frequency separations near extremal Kerr.

python work/throat/qnm_detunings.py
Implements the angular spectral and radial three-term continued fraction
equations of Cook and Zalutskiy (arXiv:1410.7698), in units M=1. Only l=m
and the n=0,1 branches are selected. No network or writes.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import sys

sys.dont_write_bytecode = True
import numpy as np
from scipy.linalg import eigvals
from scipy.optimize import root

from kerr_weights import angular_matrix, conformal_weight, spherical_basis


def leaver_residual(omega, spin, m, overtone, depth, angular_depth):
    s = -2
    # The desired l=m branch starts at the lowest angular eigenvalue.
    angular = eigvals(angular_matrix(s, m, spin * omega, angular_depth), check_finite=False)
    separation = angular[np.argmin(angular.real)]
    root_horizons = np.sqrt((1 - spin) * (1 + spin))
    outer = 1 + root_horizons
    inner = 1 - root_horizons
    xi = -s - 1j * (2 * omega * outer - m * spin) / (2 * root_horizons)
    eta = -1j * (2 * omega * inner - m * spin) / (2 * root_horizons)
    p = 1j * omega * root_horizons
    alpha = 1 + 2 * s + xi + eta - 2j * omega
    gamma = 1 + s + 2 * eta
    delta = 1 + s + 2 * xi
    sigma = (separation + (spin**2 - 8) * omega**2
             + p * (2 * alpha + gamma - delta)
             + (1 + s - (gamma + delta) / 2) * (s + (gamma + delta) / 2))

    # Three-term relation upper_j*c_{j+1}+diag_j*c_j+lower_j*c_{j-1}=0.
    # Schur complements to the right and left make the effective diagonal
    # at the overtone index vanish on a QNM. Use c_{N+1}/c_N ~ 1 at depth N.
    j = np.arange(depth + 1, dtype=float)
    upper = (j + 1) * (j + delta)
    diag = -2 * j**2 + (4 * p - 2 * alpha + gamma - delta) * j + alpha * (4 * p - delta) - sigma
    lower = (j + alpha - 1) * (j + alpha - gamma)
    effective = diag[-1] + upper[-1]
    for i in range(depth - 1, overtone - 1, -1):
        effective = diag[i] - upper[i] * lower[i + 1] / effective
    if overtone == 1:
        effective -= lower[1] * upper[0] / diag[0]
    return effective


def solve_mode(spin, m, overtone, guess, depth, angular_depth):
    def residual(vector):
        value = leaver_residual(complex(*vector), spin, m, overtone, depth, angular_depth)
        return [value.real, value.imag]

    answer = root(residual, [guess.real, guess.imag], tol=1e-11)
    if np.linalg.norm(answer.fun) > 2e-8:
        raise ArithmeticError(f"QNM did not converge at {(spin, m, overtone)}: {answer}")
    return complex(*answer.x)


def main():
    mode_labels = ((2, 0), (2, 1), (4, 0))
    schwarzschild = (0.3736716844 - 0.0889623157j, 0.3467109969 - 0.2739148753j,
                     0.8091783775 - 0.0941639610j)
    check = [solve_mode(0, m, n, guess, 500, 18)
             for (m, n), guess in zip(mode_labels, schwarzschild)]
    assert np.max(np.abs(np.array(check) - schwarzschild)) < 2e-9
    print("Schwarzschild M*omega reference residual:", np.max(np.abs(np.array(check) - schwarzschild)))

    delta = {m: conformal_weight(-2, m, spherical_basis(-2, m, m/2, 30)[0]).imag for m in (2, 4)}
    print("chi      M*omega220              M*omega221              M*omega440"
          "              |D2|/gamma440   |D3|/gamma221  max depth change")
    for spin in (0.95, 0.99, 0.998, 0.999, 0.9999):
        root_horizons = np.sqrt((1 - spin) * (1 + spin))
        omega_h = spin / (2 * (1 + root_horizons))
        kappa = root_horizons / (2 * (1 + root_horizons))
        frequencies = []
        error = 0.0
        for m, n in mode_labels:
            seed = m * omega_h + kappa * (m - delta[m] - (n + 0.5) * 1j)
            rough = solve_mode(spin, m, n, seed, 3000, 24)
            precise = solve_mode(spin, m, n, rough, 6500, 32)
            error = max(error, abs(precise - rough))
            frequencies.append(precise)
        fundamental, overtone, fourth = frequencies
        assert 2.5 < overtone.imag / fundamental.imag < 3.5
        assert error < 1e-8
        quadratic = abs(2 * fundamental - fourth) / abs(fourth.imag)
        cubic = abs(2 * fundamental - fundamental.conjugate() - overtone) / abs(overtone.imag)
        print(f"{spin:.4f}   {fundamental:.9f}   {overtone:.9f}   {fourth:.9f}"
              f"   {quadratic:12.8f}   {cubic:13.8f}    {error:.2e}")


if __name__ == "__main__":
    main()
