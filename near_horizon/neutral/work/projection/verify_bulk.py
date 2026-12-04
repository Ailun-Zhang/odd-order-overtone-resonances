"""Check the charged EF radial equation and tabulate its approach to a pole."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path

import mpmath as mp


def main():
    mp.mp.dps = 70
    p = mp.mpf("0.5") - 1j * mp.mpf("2.05092896617799")
    e = mp.mpf(2)
    a = p - 1j * e
    mu2 = p * (p - 1) + e * e
    nu0 = e - 1j * p
    destination = Path(__file__).resolve().parents[2] / "data" / "projection_pole.csv"

    def fundamental(x):
        return mp.power(1 + x, -a)

    def forced(s, x):
        return -(p + a * s / (1 + x)) * fundamental(x) / (2 * s * (s + 1))

    def daughter(x):
        return fundamental(x) * (1 - a / (p * (1 + x)))

    def wave(nu, field, x):
        return ((x * x - 1) * mp.diff(field, x, 2)
                + (2 * x - 2j * e * (x - 1) - 2j * nu) * mp.diff(field, x)
                - (mu2 + 1j * e) * field(x))

    # Positive bases exclude any change of complex-power branch.
    rows = []
    maximum_residual = mp.mpf(0)
    for x in map(mp.mpf, ("1", "1.2", "5", "30")):
        assert abs(wave(nu0, fundamental, x)) < mp.mpf("1e-65")
        assert abs(wave(nu0 - 1j, daughter, x)) < mp.mpf("1e-65")
        target = (p / 2) * daughter(x) / fundamental(x)
        previous = None
        for frequency_offset in map(mp.mpf, ("1e-2", "1e-4", "1e-8", "1e-12")):
            s = -1 - 1j * frequency_offset
            scaled = (s + 1) * forced(s, x) / fundamental(x)
            error = abs(scaled - target)
            residual = abs(wave(nu0 + 1j * s, lambda y: forced(s, y), x)
                           - mp.diff(fundamental, x, 2))
            maximum_residual = max(maximum_residual, residual)
            assert residual < mp.mpf("1e-53")
            assert previous is None or error < previous
            previous = error
            rows.append((x, frequency_offset, scaled.real, scaled.imag,
                         target.real, target.imag, error, residual))

    with destination.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(("r_over_kappa", "real_nu_offset", "scaled_response_real",
                         "scaled_response_imag", "exact_s_residue_real",
                         "exact_s_residue_imag", "absolute_pole_error",
                         "absolute_radial_ode_residual"))
        writer.writerows([mp.nstr(number, 19) for number in row] for row in rows)
    print(f"{len(rows)} radial tests, largest differential residual "
          f"{mp.nstr(maximum_residual, 5)}")


if __name__ == "__main__":
    main()

