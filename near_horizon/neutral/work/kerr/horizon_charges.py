'Quadratic horizon-cut charge response to one gravitational QNM.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
from decimal import Decimal as D, getcontext
from math import cos, exp, pi, sin
from pathlib import Path

from scipy.integrate import quad


getcontext().prec = 55
ROOT = Path(__file__).resolve().parents[2]
SPECTRUM = (_RELEASE_ROOT / 'spectrum/ladder') / "data" / "zdm_mst.csv"
TARGET = ROOT / "data" / "kerr_horizon_charges.csv"
DELTA = D("2.05092896617799")
M_AZIMUTH = D(2)


def responses(epsilon, real_corotating, damping):
    """Inputs use M=1 and surface-gravity units for frequencies."""
    spin = (1 - epsilon**2).sqrt()
    x = spin / (1 + epsilon)  # 8 pi J / A
    area = (real_corotating**2 + damping**2) / (8 * damping * (1 + 2 * damping))
    angular = M_AZIMUTH * real_corotating / (8 * damping * x)
    eps_change = (1 - epsilon**2) * (area - angular)
    log_mass = (epsilon * area + (1 - epsilon) * angular) / 2
    eps_log_kappa = eps_change / (1 + epsilon) - epsilon * log_mass
    eps_omega_over_kappa = spin * (angular - area - log_mass)
    return area, angular, eps_change, eps_log_kappa, eps_omega_over_kappa


def check_fluxes(real_corotating, damping, expected_area, expected_angular, x):
    """Integrate the real field products over angle, followed by the causal integrals."""
    m = float(M_AZIMUTH)

    def first_v_derivative(phi):
        return real_corotating * sin(m * phi) - damping * cos(m * phi)

    # One real polarization cos(m phi) has mean square 1/2.
    shear_square = quad(lambda phi: (first_v_derivative(phi) / 2) ** 2, 0, 2 * pi)[0] / pi
    shear_spin = quad(
        lambda phi: (first_v_derivative(phi) / 2) * (-m * sin(m * phi)), 0, 2 * pi
    )[0] / pi
    expansion = quad(lambda s: shear_square * exp(-(1 + 2 * damping) * s), 0, float("inf"))[0]
    area = quad(lambda s: expansion * exp(-2 * damping * s), 0, float("inf"))[0]
    angular = quad(lambda s: -shear_spin * exp(-2 * damping * s) / (2 * x), 0, float("inf"))[0]
    assert abs(area - expected_area) < 5e-12
    assert abs(angular - expected_angular) < 5e-12


def check_charge_derivatives(epsilon, coefficients):
    """Differentiate the nonlinear Kerr functions using opposite displacements."""
    area, angular, eps_change, eps_log_kappa, eps_omega = coefficients
    x0 = ((1 - epsilon) / (1 + epsilon)).sqrt()
    kappa0 = epsilon / (2 * (1 + epsilon))
    h = D("1e-15")

    def perturbed(s):
        area_ratio, spin_ratio = 1 + s * area, 1 + s * angular
        x = x0 * spin_ratio / area_ratio
        e = (1 - x*x) / (1 + x*x)
        mass = (area_ratio * (1 + x*x) / (1 + x0*x0)).sqrt()
        return e, e / (2 * mass * (1 + e)), x / (2 * mass)

    plus, minus = perturbed(h), perturbed(-h)
    numerical = [(hi - lo) / (2 * h) for hi, lo in zip(plus, minus)]
    assert abs(numerical[0] - eps_change) < D("1e-24")
    assert abs(epsilon * numerical[1] / kappa0 - eps_log_kappa) < D("1e-24")
    assert abs(epsilon * numerical[2] / kappa0 - eps_omega) < D("1e-24")


def main():
    inputs = []
    with SPECTRUM.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            e, wr, wi = (D(row[key]) for key in ("epsilon", "w0_re", "w0_im"))
            kappa = e / (2 * (1 + e))
            omega = (1 - e*e).sqrt() / (2 * (1 + e))
            inputs.append(("matched_MST", e, (wr - M_AZIMUTH * omega) / kappa, -wi / kappa))
    inputs.append(("pure_throat_limit", D(0), M_AZIMUTH - DELTA, D("0.5")))
    with TARGET.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("frequency_source", "epsilon", "re_k_over_kappa", "gamma_over_kappa",
                         "dA_over_A", "dJ_over_J", "d_epsilon_K", "epsilon_dkappa_over_kappa",
                         "epsilon_dOmega_over_kappa"))
        for source, e, real_k, gamma in inputs:
            coeffs = responses(e, real_k, gamma)
            x = ((1 - e) / (1 + e)).sqrt()
            check_fluxes(float(real_k), float(gamma), float(coeffs[0]), float(coeffs[1]), float(x))
            if e > 0:
                check_charge_derivatives(e, coeffs)
            values = (e, real_k, gamma, *coeffs)
            writer.writerow((source, *(format(value, ".14g") for value in values)))
    print(f"Verified {len(inputs)} horizon-charge rows in {TARGET.name}.")


if __name__ == "__main__":
    main()

