'offset: per-pair and per-multipole decomposition of z, one subprocess per configuration.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GRIDS = {"ref": (60, 16, 10, 24, .021, .23), "coarse": (63, 11, 9, 18, .023, .21),
         "a66": (66, 16, 10, 24, .021, .23), "a69": (69, 16, 10, 24, .021, .23),
         "a73": (73, 16, 10, 24, .021, .23), "a63": (63, 16, 10, 24, .021, .23)}
PAIRS = {"00c0": ["00", "0c0"], "01c0": ["01", "0c0", "1c0"], "01c1": ["01", "0c1", "1c1"],
         "00c1": ["00", "0c1"], "11c0": ["11", "1c0"], "11c1": ["11", "1c1"]}
NEUTRAL = ("0c0", "1c0", "0c1", "1c1")
ONAXIS = ("0c0", "1c1")


def configs(channel, which):
    if which == "decomp-lf":
        for name, extra in configs(channel, "decomp"):
            yield "lf-"+name, extra+["--logfix"]
    elif which == "lips-lf":
        for name, extra in configs(channel, "lips"):
            yield "lf-"+name, extra+["--logfix"]
    elif which == "decomp":
        yield "full", []
        yield "none", ["--only", "none"]
        for p in PAIRS[channel]:
            yield f"only-{p}", ["--only", p]
            if p in NEUTRAL:
                for ell in range(5):
                    yield f"only-{p}-{ell}", ["--only", f"{p}:{ell}"]
    elif which == "lips":
        for p in PAIRS[channel]:
            if p in ONAXIS:
                for side in ("plus", "minus"):
                    yield f"lip-{p}-{side}", ["--lip", f"{p}={side}"]
                for ell in (2, 3, 4):
                    yield f"lip-{p}-{ell}-plus", ["--lip", f"{p}:{ell}=plus"]
    else:
        raise ValueError(which)


def run(grid, channel, name, extra):
    angle, degree, angular, points, rho, horizon = GRIDS[grid]
    tag = grid if name == "full" else f"{grid}_{name}"
    if name == "lf-full":
        tag = f"{grid}_lf-full"
    command = [sys.executable, "-B", "work/compute_channel.py", channel, "--tag", tag,
               "--angle", angle, "--degree", degree, "--angular", angular, "--points", points,
               "--rho", rho, "--h-radius", horizon, "--primary-only", *extra]
    log = DATA / f"log_{channel}_{tag}.txt"
    with log.open("w") as stream:
        subprocess.run(list(map(str, command)), cwd=ROOT, check=True, stdout=stream,
                       stderr=subprocess.STDOUT)
    with (DATA / f"result_{channel}_{tag}.csv").open() as f:
        row = next(csv.DictReader(f))
    z = complex(float(row["z_re"]), float(row["z_im"]))
    print(channel, tag, z, flush=True)
    return channel, tag, z


if __name__ == "__main__":
    grid, which, *channels = sys.argv[1:]
    jobs = [(grid, c, n, e) for c in channels for n, e in configs(c, which)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda j: run(*j), jobs))
