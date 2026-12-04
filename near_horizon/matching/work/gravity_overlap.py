'The growing throat density for two scale continuations and a vacuum slope.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJECTION_DIR = (_RELEASE_ROOT / 'near_horizon/projection') / "work"
sys.path.insert(0, str(PROJECTION_DIR))
from gravity_controls import Grid, P, K2, calibrate, duals, pair, einstein, range_check
from gravity_mouth import exp_minus_tau
from slope import values as slope_values


def main():
    with np.load(PROJECTION_DIR / "gravity_primary_metrics.npz") as archive:
        primary = dict(archive)
    lam = complex(primary["nj"])
    cal, _, _ = calibrate(primary, 17, 44, 6)
    print("lambda_J", lam, "calibration", cal)
    with (HERE / "gravity_overlap.csv").open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow("x range_C current_C scale_tangent_C sum_C vacuum_slope_C slope_current_C".split())
        for x in (8., 128., 2048., 8192., 32768., 131072., 524288., 2097152.):
            g = Grid(x, 42)
            # Extra h2 tangent is -lambda*f*gamma, so the cubic source has a plus sign.
            src = einstein(g.bg, g.h, exp_minus_tau(g.gamma))[3]
            scale = lam*P/K2*(pair(duals(g, 0), src)@cal)
            ran, flux = range_check(x, cal, lam)
            slope, flux_s = slope_values(x, cal)
            fac = x**(2*P-1)
            flux_fac = fac*(2-2*P)/x
            row = x, ran*fac, flux*flux_fac, scale*fac, (ran+scale)*fac, slope*fac, flux_s*flux_fac
            w.writerow(row)
            print(*row, flush=True)


if __name__ == "__main__":
    main()
