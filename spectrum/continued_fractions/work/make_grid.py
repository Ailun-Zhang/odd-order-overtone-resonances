"""Construct the common spin grid in M=1 units, preserving all reporting spins."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import math
from pathlib import Path

import numpy as np


def spin_grid():
    endpoint = .99999
    spins = {round(j*.05, 12) for j in range(20)}
    spins.update((.975, .985, .99, .995, .999, .9999, endpoint))
    eps_end = math.sqrt((1-endpoint)*(1+endpoint))
    for eps in np.geomspace(.25, eps_end, 28)[1:-1]:
        spins.add(math.sqrt((1-eps)*(1+eps)))
    return [(chi, math.sqrt((1-chi)*(1+chi))) for chi in sorted(spins)]


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1]/"data"/"spin_grid.csv"
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("chi", "eps"))
        writer.writerows(spin_grid())
