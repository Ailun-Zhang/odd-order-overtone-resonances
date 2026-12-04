"""Nonzero spin self-sources and the two independent halves of the radial overlap.

Run from the project root with Python 3.12, mpmath, NumPy and SciPy.
The angular eigenproblem uses the spin-weighted spherical spectral basis.
The quadrature uses the unintegrated Teukolsky radial Green numerator.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path

import numpy as np
from mpmath import mp
from scipy.special import eval_jacobi, roots_legendre


ROOT = Path(__file__).resolve().parents[2]


def lowest_angular_mode(spin, azimuth, size):
    """Exact matrix elements of x and x^2 at real c=m/2; l_min=m."""
    xop = mp.matrix(size + 1)
    for i in range(size + 1):
        ell = azimuth + i
        xop[i, i] = -spin * azimuth / mp.mpf(ell * (ell + 1))
        if i < size:
            n = ell + 1
            xop[i, i + 1] = xop[i + 1, i] = (
                mp.sqrt((n*n - azimuth**2) * (n*n - spin**2))
                / (n * mp.sqrt((2*n-1) * (2*n+1)))
            )
    c = mp.mpf(azimuth)/2
    # The additional basis element retains the boundary contribution to x^2.
    x2 = (xop * xop)[:size, :size]
    angular = 2*c*spin*xop[:size, :size] - c*c*x2
    for i in range(size):
        ell = azimuth + i
        angular[i, i] += ell*(ell+1) - spin*(spin+1)
    vals, vec = mp.eigsy(angular)
    return vals[0], vec[:, 0]


def angular_projection(spin, azimuth, coeffs, nodes):
    """Angular self-projection in harmonics S(x) exp(im phi)/sqrt(2 pi)."""
    x, w = roots_legendre(nodes)
    a, b = azimuth + spin, azimuth - spin
    envelope = (1-x)**(a/2) * (1+x)**(b/2)
    basis = []
    for n in range(len(coeffs)):
        fn = envelope * eval_jacobi(n, a, b, x)
        basis.append(fn / np.sqrt(w @ (fn*fn)))
    func = np.asarray([float(v) for v in coeffs]) @ np.asarray(basis)
    return float(w @ func**4)/(2*np.pi), float(w @ func**2)


def radial_check(spin, azimuth, delta, dps):
    with mp.workdps(dps):
        p = mp.mpf(1)/2 - mp.j*delta
        q = p+1
        cc = -spin - p - mp.j*azimuth
        alpha = -spin - p.conjugate() + mp.j*azimuth
        vertex_constant = mp.fprod(alpha - k for k in range(-2*spin))

        def integrand(y):
            v = y * (1+y)
            src = mp.power(y, -spin-q/2-mp.j*azimuth/2) * mp.power(
                1+y, -q/2+mp.j*azimuth/2
            )
            daughter = (1-2*p*y/cc) * src
            return v**spin * daughter * src

        # y=x^8 on the horizon half, y=x^-8 on the boundary half.
        # Re C1 >= 1/2 and Re(2p)=1 for all table rows.
        lower = mp.quad(lambda x: 8*x**7*integrand(x**8), [0, .5, 1])
        upper = mp.quad(lambda x: 8*x**-9*integrand(x**-8), [0, .5, 1])
        primitive_at_one = mp.power(2, spin-p+mp.j*azimuth) / cc
        return vertex_constant, lower, upper, abs(lower-primitive_at_one)


def main():
    mp.dps = 72
    rows = []
    for spin in (-1, -2):
        azimuth = 2
        a16, vec16 = lowest_angular_mode(spin, azimuth, 16)
        a28, vec28 = lowest_angular_mode(spin, azimuth, 28)
        delta = mp.sqrt(mp.mpf(7)*azimuth**2/4 - (spin+mp.mpf('.5'))**2 - a28)
        angular, norm = angular_projection(spin, azimuth, vec28, 180)
        angular_coarse, _ = angular_projection(spin, azimuth, vec16, 120)
        check52 = radial_check(spin, azimuth, delta, 52)
        constant, low, high, boundary_error = radial_check(spin, azimuth, delta, 72)
        fields = {
            "s": spin,
            "ell": azimuth,
            "m": azimuth,
            "c": azimuth/2,
            "A": mp.nstr(a28, 28),
            "A_change_16_to_28": mp.nstr(abs(a28 - a16), 5),
            "delta": mp.nstr(delta, 28),
            "Re_nu0_and_nu1": mp.nstr(azimuth-delta, 22),
            "Im_nu0": "-0.5",
            "Im_nu1": "-1.5",
            "Q_angular": format(angular, ".16g"),
            "Q_change_120_to_180_nodes_and_16_to_28_basis": format(abs(angular-angular_coarse), ".4g"),
            "S_norm_error": format(abs(norm-1), ".4g"),
            "vertex_radial_multiplier_re": mp.nstr(constant.real, 18),
            "vertex_radial_multiplier_im": mp.nstr(constant.imag, 4),
            "full_source_multiplier": mp.nstr(angular*constant.real, 16),
            "I_y_0_to_1_re": mp.nstr(low.real, 20),
            "I_y_0_to_1_im": mp.nstr(low.imag, 20),
            "I_y_1_to_inf_re": mp.nstr(high.real, 20),
            "I_y_1_to_inf_im": mp.nstr(high.imag, 20),
            "abs_radial_sum_52dps": mp.nstr(abs(check52[1]+check52[2]), 5),
            "abs_radial_sum_72dps": mp.nstr(abs(low+high), 5),
            "lower_vs_exact_partial_72dps": mp.nstr(boundary_error, 5),
            "max_half_change_52_to_72dps": mp.nstr(max(abs(low-check52[1]), abs(high-check52[2])), 5),
        }
        assert abs(low+high) < mp.mpf("1e-65")
        assert abs(low) > mp.mpf("0.01") and abs(constant) > mp.mpf("0.1")
        assert boundary_error < mp.mpf("1e-65")
        assert abs(angular-angular_coarse) < 5e-13 and angular > 0
        rows.append(fields)
    dest = ROOT / "data/spin_overlap.csv"
    with dest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
