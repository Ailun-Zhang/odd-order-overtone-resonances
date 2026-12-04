'offset: full z on contours above the critical angle (one subprocess per channel and grid).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GRIDS = {"a70": (70, 16, 10, 24, .021, .23), "a72": (72, 14, 9, 20, .023, .21),
         "a66": (66, 16, 10, 24, .021, .23)}

def run(channel, grid):
    angle, degree, angular, points, rho, horizon = GRIDS[grid]
    cmd = [sys.executable, "-B", "work/compute_channel.py", channel, "--tag", grid, "--angle", angle,
           "--degree", degree, "--angular", angular, "--points", points, "--rho", rho,
           "--h-radius", horizon, "--primary-only"]
    with (DATA / f"log_{channel}_{grid}.txt").open("w") as s:
        subprocess.run(list(map(str, cmd)), cwd=ROOT, check=True, stdout=s, stderr=subprocess.STDOUT)
    with (DATA / f"result_{channel}_{grid}.csv").open() as f:
        row = next(csv.DictReader(f))
    print(channel, grid, row["z_re"], row["z_im"], "ratio", row["ratio_re"], row["ratio_im"], flush=True)

if __name__ == "__main__":
    grids = sys.argv[1].split(",")
    jobs = [(c, g) for c in sys.argv[2:] for g in grids]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda j: run(*j), jobs))
