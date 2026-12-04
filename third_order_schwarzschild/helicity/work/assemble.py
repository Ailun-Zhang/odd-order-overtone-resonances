'offset: assemble per-pair / per-multipole parts of z from decompose.py results and check closure.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PAIRS = {"00c0": ["00", "0c0"], "01c0": ["01", "0c0", "1c0"], "01c1": ["01", "0c1", "1c1"],
         "00c1": ["00", "0c1"], "11c0": ["11", "1c0"], "11c1": ["11", "1c1"]}
NEUTRAL = ("0c0", "1c0", "0c1", "1c1")


def z_of(channel, tag):
    path = DATA / f"result_{channel}_{tag}.csv"
    if not path.exists():
        return None
    with path.open() as f:
        row = next(csv.DictReader(f))
    return complex(float(row["z_re"]), float(row["z_im"]))


def ky(channel):
    with (DATA / "ky_fig3_z22.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if r["channel"] == channel and r["chi"] == "0.00")
    return complex(float(row["z_re"]), float(row["z_im"]))


def checks(channel, tag):
    path = DATA / f"end_{channel}_{tag}.npz"
    with np.load(path) as d:
        return {k: float(d[k]) for k in ("shear_error", "scri_pole", "lie_residual", "horizon_pole")}


def parts(channel, grid="ref"):
    full = z_of(channel, grid)
    none = z_of(channel, f"{grid}_none")
    out = {"full": full, "direct": none}
    for p in PAIRS[channel]:
        out[p] = z_of(channel, f"{grid}_only-{p}") - none
        if p in NEUTRAL:
            for ell in range(5):
                z = z_of(channel, f"{grid}_only-{p}-{ell}")
                out[f"{p}:{ell}"] = None if z is None else z - none
    return out


def fmt(z):
    return f"{z.real:+.9f}{z.imag:+.9f}i"


if __name__ == "__main__":
    grid = sys.argv[1] if len(sys.argv) > 1 else "ref"
    rows = []
    for channel in sys.argv[2:] or ["00c0", "01c0", "01c1", "00c1", "11c0"]:
        d = parts(channel, grid)
        total = d["direct"] + sum(d[p] for p in PAIRS[channel])
        print(f"== {channel}  full {fmt(d['full'])}  KY {fmt(ky(channel))}  "
              f"KY-full {fmt(ky(channel)-d['full'])}  closure |direct+pairs-full| {abs(total-d['full']):.2e}")
        print(f"   direct {fmt(d['direct'])}")
        for p in PAIRS[channel]:
            line = f"   pair {p:4s} {fmt(d[p])}"
            if p in NEUTRAL:
                ells = [d[f'{p}:{ell}'] for ell in range(5)]
                line += f"   multipole closure {abs(sum(ells)-d[p]):.2e}"
                print(line)
                for ell, z in enumerate(ells):
                    print(f"        L={ell} {fmt(z)}")
            else:
                print(line)
        for key, z in d.items():
            rows.append(dict(channel=channel, grid=grid, part=key, re=z.real, im=z.imag))
        rows.append(dict(channel=channel, grid=grid, part="KY", re=ky(channel).real, im=ky(channel).imag))
    with (DATA / f"decomposition_{grid}.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
