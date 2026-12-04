"""Split source samples on complex contours and on a horizon Cauchy circle."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
import os
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np
from split_source import NAMES, DATA, raw_pieces, circle_values
from phase_source import ring
from multidomain import MultiDomain

BOUNDS = (0., .015, .035, .070, .14, .27, .48, .70, .85, 1.)


def horizon(radius, count, angular, tag):
    before = time.perf_counter()
    grid = ring(0., radius, count)
    raw = raw_pieces(grid, angular, check_total=True)
    transform = np.fft.fft(raw, axis=1)/count
    powers = np.arange(-6, 24)
    coeffs = transform[:, powers % count]/radius**powers
    names = NAMES + ["unsplit"]
    rows = [dict(component=name, power_y=k, re=z.real, im=z.imag)
            for name, values in zip(names, coeffs) for k, z in zip(powers, values)]
    path = DATA / f"volume_horizon_{tag}.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("max absolute horizon linearity error", np.max(abs(raw[:-1].sum(axis=0)-raw[-1])),
          "elapsed", time.perf_counter()-before, flush=True)
    print("raw y^-3 to -1", dict(zip(names, coeffs[:, 3:6].round(9))), flush=True)


def contour(angle, degree, angular, n, step, tag):
    before = time.perf_counter()
    g = MultiDomain(angle=angle, degree=degree, boundaries=BOUNDS)
    mask = (abs(g.sigma) >= .013) & (abs(1-g.sigma) >= .105)
    nodes = np.unique(g.t[mask])
    sigma = nodes/(g.a+(1-g.a)*nodes)
    path = DATA/f"volume_nodes_{tag}.csv"
    names = NAMES+["unsplit"]
    print("Evaluating", len(nodes), "interior points", flush=True)
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["t", "sigma_re", "sigma_im"]+
                        [j+"_"+p for j in names for p in ("re","im")])
        for start in range(0, len(nodes), 2):
            vals = circle_values(1-sigma[start:start+2], n=n, step=step, angular=angular,
                                 batch=1, check_total=True)
            for j, (pt, s) in enumerate(zip(nodes[start:start+2], sigma[start:start+2])):
                writer.writerow([pt, s.real, s.imag]+[v for z in vals[:, j] for v in (z.real,z.imag)])
            stream.flush()
            if start and start % 20 == 0:
                print(tag, "completed", start+2, "of", len(nodes),
                      "elapsed", round(time.perf_counter()-before, 1), flush=True)
    print(tag, "elapsed", round(time.perf_counter()-before, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("horizon", "contour"))
    parser.add_argument("--angle", type=float, default=63)
    parser.add_argument("--degree", type=int, default=15)
    parser.add_argument("--angular", type=int, default=9)
    parser.add_argument("--n", type=int, default=24)
    parser.add_argument("--step", type=float, default=.32)
    parser.add_argument("--radius", type=float, default=.21)
    parser.add_argument("--count", type=int, default=80)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if args.mode == "horizon":
        horizon(args.radius,args.count,args.angular,args.tag)
    else:
        contour(args.angle,args.degree,args.angular,args.n,args.step,args.tag)

