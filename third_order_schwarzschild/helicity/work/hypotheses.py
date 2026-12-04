"offset: test 'KY = ours + sum_X (alpha_X - 1) part_X' across the discrepant channels."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import itertools
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PAIRS = {"00c0": ["00", "0c0"], "01c0": ["01", "0c0", "1c0"], "01c1": ["01", "0c1", "1c1"],
         "00c1": ["00", "0c1"], "11c0": ["11", "1c0"], "11c1": ["11", "1c1"]}
ONAXIS = {"00c0": "0c0", "01c0": "0c0", "01c1": "1c1", "11c1": "1c1"}
GRID = {"00c0": "ref", "01c0": "ref", "01c1": "ref", "00c1": "ref", "11c0": "a69", "11c1": "a73"}
DISCREPANT = ["00c0", "01c0", "01c1", "11c1"]


def row(channel, tag):
    with (DATA / f"result_{channel}_{tag}.csv").open() as f:
        r = next(csv.DictReader(f))
    return (complex(float(r["z_re"]), float(r["z_im"])),
            complex(float(r.get("log_b_re", 0) or 0), float(r.get("log_b_im", 0) or 0)))


def ky(channel):
    with (DATA / "ky_fig3_z22.csv").open() as f:
        r = next(r for r in csv.DictReader(f) if r["channel"] == channel and r["chi"] == "0.00")
    return complex(float(r["z_re"]), float(r["z_im"]))


def load(channel, grid=None):
    g = grid or GRID[channel]
    full, _ = row(channel, f"{g}_lf-full")
    none, bnone = row(channel, f"{g}_lf-none")
    parts = {"direct": (none, bnone)}
    for p in PAIRS[channel]:
        z, b = row(channel, f"{g}_lf-only-{p}")
        parts[p] = (z-none, b-bnone)
        if p[1] == "c":
            for ell in range(5):
                z, b = row(channel, f"{g}_lf-only-{p}-{ell}")
                parts[f"{p}:{ell}"] = (z-none, b-bnone)
    return full, parts


def sector(parts, pair, ells):
    z = sum(parts[f"{pair}:{l}"][0] for l in ells)
    b = sum(parts[f"{pair}:{l}"][1] for l in ells)
    return z, np.sqrt(6)*b


def fit_linear(columns, target, lam):
    """Least squares for complex (alpha_X - 1) with parts P_X + lam*sqrt6*b_X."""
    ncol = len(columns[0])
    rows, rhs = [], []
    for cols, t in zip(columns, target):
        re, im = [], []
        for z, bv in cols:
            v = z+lam*bv
            re += [v.real, -v.imag]; im += [v.imag, v.real]
        rows += [re, im]; rhs += [t.real, t.imag]
    A, y = np.array(rows), np.array(rhs)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = (y-A @ sol).reshape(-1, 2) @ np.array([1, 1j])
    return [complex(sol[2*i], sol[2*i+1]) for i in range(ncol)], res


def fit(columns, target, with_log, scale):
    if not with_log:
        coeff, res = fit_linear(columns, target, 0.)
        return coeff, 0., res
    best = None
    for lam in np.linspace(-12, 12, 2401):
        coeff, res = fit_linear(columns, target, lam)
        score = max(abs(r)/s for r, s in zip(res, scale))
        if best is None or score < best[0]:
            best = (score, coeff, lam, res)
    return best[1], best[2], best[3]


if __name__ == "__main__":
    data = {c: load(c) for c in DISCREPANT}
    delta = {c: ky(c)-data[c][0] for c in DISCREPANT}
    print("delta = KY - ours:", {c: f"{d:.6f}" for c, d in delta.items()})
    choices = {"L0": [0], "L1": [1], "L2": [2], "L3": [3], "L4": [4], "L01": [0, 1], "L234": [2, 3, 4],
               "L024": [0, 2, 4], "L13": [1, 3], "all": [0, 1, 2, 3, 4], "L02": [0, 2], "L12": [1, 2]}
    out = []
    for nset in (1, 2):
        for combo in itertools.combinations(choices, nset):
            if nset == 2 and set(choices[combo[0]]) & set(choices[combo[1]]):
                continue
            for with_log in (False, True):
                cols = []
                for c in DISCREPANT:
                    full, parts = data[c]
                    cols.append([sector(parts, ONAXIS[c], choices[k]) for k in combo])
                coeff, lam, res = fit(cols, [delta[c] for c in DISCREPANT], with_log,
                                      [abs(ky(c)) for c in DISCREPANT])
                rel = [abs(r)/abs(ky(c)) for r, c in zip(res, DISCREPANT)]
                out.append(dict(hyp="+".join(combo), log=with_log, maxrel=max(rel),
                                alpha=";".join(f"{1+a:.4f}" for a in coeff), lam=lam,
                                **{f"rel_{c}": r for c, r in zip(DISCREPANT, rel)}))
    out.sort(key=lambda d: d["maxrel"])
    for d in out[:25]:
        print(f"{d['hyp']:12s} log={d['log']!s:5s} max|res|/|KY|={d['maxrel']:.4f} alpha={d['alpha']} "
              f"lam={d['lam']:+.3f} per-channel {[round(d['rel_'+c],4) for c in DISCREPANT]}")
    with (DATA / "hypotheses_onaxis.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
