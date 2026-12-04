"""Check the open JT clock against its finite-flux Bessel solution.

Run with Python 3.12 and mpmath. b = P/(C kappa**3).
The CSV fixes the homogeneous daughter by an SL(2,R) choice.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
from pathlib import Path

import mpmath as mp


def exact_boundary_ratio(tau, strength, weight):
    argument_scale = mp.sqrt(2 * strength)
    argument = argument_scale * mp.exp(-tau / 2)
    # This J_1 admixture fixes the analytic homogeneous-daughter term at O(b).
    admixture = mp.log(argument_scale / 2) + mp.euler - mp.mpf(1) / 2
    growing = argument_scale * (
        -mp.pi * mp.bessely(1, argument) / 2
        + admixture * mp.besselj(1, argument)
    )
    return mp.exp(weight * tau) * mp.power(growing, -2 * weight)


def main():
    mp.mp.dps = 65
    weight = mp.mpf(1) / 2 - mp.j * mp.mpf("2.0509")
    rows = []
    strengths = [mp.mpf(x) for x in ("0.01", "0.001", "0.0001", "1e-10")]
    times = [mp.mpf(x) for x in ("0.25", "0.75", "1", "2", "3.5")]
    for strength in strengths:
        for tau in times:
            measured = (exact_boundary_ratio(tau, strength, weight) - 1) / strength
            predicted = -weight * tau * mp.exp(-tau)
            defect = abs((measured - predicted) / predicted)
            rows.append((tau, strength, measured.real, measured.imag,
                         predicted.real, predicted.imag, defect))
        largest = max(row[-1] for row in rows if row[1] == strength)
        print(f"b={mp.nstr(strength, 4)}, max relative defect {mp.nstr(largest, 9)}")
        assert largest < 2 * strength

    data_path = Path(__file__).resolve().parents[2] / "data" / "jt_open_bessel.csv"
    with data_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(("tau", "b", "exact_difference_over_b_re",
                         "exact_difference_over_b_im", "linear_prediction_re",
                         "linear_prediction_im", "relative_defect"))
        for row in rows:
            writer.writerow(mp.nstr(value, 24) for value in row)


if __name__ == "__main__":
    main()

