'Direct finite-part integral of the pure scalar cubic, split at u=1/2.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path

import mpmath as mp


def half_integrals(m, delta, digits):
    with mp.workdps(digits):
        p = mp.mpf("0.5") - mp.j * mp.mpf(delta)
        c = -p - mp.j * m
        b = p - mp.j * m
        half = mp.mpf("0.5")

        def lower(z):
            u = half * z**4
            log_factor = (2*p-1) * mp.log1p(-u)
            # expm1 keeps G(u)-1 resolved next to the future horizon.
            remainder = mp.expm1(log_factor) - (b/c)*u*mp.exp(log_factor)
            return 4 * u**c * remainder / z

        def upper(z):
            v = half * z**2
            return 2 * v**(2*p) * (1-v)**(c-1) * (1-(b/c)*(1-v)) / z

        pieces = [0, mp.mpf("0.125"), half, 1]
        left = half**c/c + mp.quad(lower, pieces)
        right = mp.quad(upper, pieces)
        return left, right


def main():
    path = Path(__file__).resolve().parents[2] / "data/scalar_pure_overlap.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ell", "m", "delta_input", "digits", "horizon_half_re",
                         "horizon_half_im", "boundary_half_re", "boundary_half_im",
                         "abs_sum", "max_half_change_from_low_precision"])
        for m, delta in [(2, "0.945958469179"), (3, "1.937835402002")]:
            low_left, low_right = half_integrals(m, delta, 45)
            with mp.workdps(70):
                left, right = half_integrals(m, delta, 70)
                residual = abs(left + right)
                scatter = max(abs(left - low_left), abs(right - low_right))
                if residual >= mp.mpf("1e-55") or scatter >= mp.mpf("1e-37"):
                    raise ArithmeticError("The independent radial pieces did not converge")
                writer.writerow([m, m, delta, 70, *[mp.nstr(x, 22) for x in
                    [left.real, left.imag, right.real, right.imag, residual, scatter]]])


if __name__ == "__main__":
    main()
