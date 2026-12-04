'populations S3c: LISA event rates above the drive (and family) thresholds, like for like.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

TRACK = Path(__file__).resolve().parents[1]
pq = sys.argv[1] if len(sys.argv) > 1 else "ky"
CCONV = [float(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [2.43, 2.56]
sys.stdout.reconfigure(encoding="utf-8")

# ---- digitize Bhagwat+22 Fig. 2 (LISA) on a fine grid (calibration of the S3 helper: tick marks, 3600x2400 raster)
X0, XD, Y2, YD = 552.5, 791.5, 388.5, 370.25
XL, XR, YT, YB = 557, 3476, 123, 1931
px_of = lambda r: X0 + XD * np.log10(r)
ly = lambda py: 2 - (py - Y2) / YD
COLS = {"HS-noSN-shortDelays": (218, 165, 32), "HS-SN-shortDelays": (165, 42, 42), "HS-noSN-Delays": (255, 0, 0),
        "HS-SN-Delays": (255, 140, 0), "LS-noSN-shortDelays": (135, 206, 235)}
im = np.asarray(Image.open(TRACK / "data" / "s3_figs" / "bhagwat22_fig2_lisa.png").convert("RGB")).astype(float)
GRID = np.logspace(np.log10(100), np.log10(4900), 120)
CURVES = {}
for name, c in COLS.items():
    m = np.sqrt(((im - np.array(c)) ** 2).sum(axis=2)) < 40
    m[:, :XL] = m[:, XR:] = False
    m[:YT, :] = m[YB:, :] = False
    vals = []
    for r in GRID:
        pc = int(round(px_of(r)))
        rows = np.where(m[:, max(XL, pc - 4):min(XR, pc + 5)].any(axis=1))[0]
        if rows.size == 0:
            vals.append(np.nan)
            continue
        cl = max(np.split(rows, np.where(np.diff(rows) > 25)[0] + 1), key=len)
        vals.append(10 ** ly(0.5 * (cl.min() + cl.max())))
    v = np.array(vals)
    for i in range(1, len(v)):
        if np.isnan(v[i]) or v[i] > v[i - 1]:
            v[i] = v[i - 1]
    CURVES[name] = v


def n_face(name, rho, beyond):
    lg, v = np.log10(GRID), np.log10(CURVES[name])
    rho = np.atleast_1d(np.asarray(rho, float))
    out = 10 ** np.interp(np.log10(np.clip(rho, GRID[0], None)), lg, v)
    out[rho > GRID[-1]] = CURVES[name][-1] if beyond == "edge" else 0.0
    return out


print("digitized face-on N(>=rho)/yr at rho = 500, 1000, 2000, 3000, 4900:")
for name in COLS:
    print(f"  {name:22s}", " ".join(f"{n_face(name, r, 'zero')[0]:.3g}" for r in (500, 1000, 2000, 3000, 4900)))

# ---- thresholds
rows = list(csv.DictReader(open(TRACK / "data" / f"s2c_lisa_incl_M1e+06_{pq}_n64.csv", encoding="utf-8")))
groups = defaultdict(list)
for r in rows:
    groups[(r["test"], int(r["t0"]), int(r["N"]), int(r["n32"]), float(r["inc"]))].append(r)
configs = sorted({k[:4] for k in groups})
incs = sorted({k[4] for k in groups})
cosg = np.cos(np.radians(incs))
out_rows = []
print(f"\nLISA rates per yr above k-sigma drive thresholds (pattern {pq}; c = {CCONV}; lower-upper over c and beyond-axis rule)")
for cfg in configs:
    test, t0, N, n32 = cfg
    # median face-on-equivalent threshold by inclination (for the summary)
    med = {inc: np.median([float(r["rho_star"]) / float(r["rho_fo_ratio"]) for r in groups[cfg + (inc,)]]) for inc in incs}
    print(f" [{test}] t0={t0} N={N} n32={n32}: median face-on-equivalent rho* by iota: " +
          ", ".join(f"{int(i)}:{med[i]:.0f}" for i in incs))
    for k in (1, 3):
        res = {}
        for name in COLS:
            vals = []
            for cc in CCONV:
                for beyond in ("zero", "edge"):
                    per_inc = []
                    for inc in incs:
                        thr = np.array([k * float(r["rho_star"]) / float(r["rho_fo_ratio"]) / cc for r in groups[cfg + (inc,)]])
                        per_inc.append(np.mean(n_face(name, thr, beyond)))
                    order = np.argsort(cosg)
                    vals.append(np.trapezoid(np.array(per_inc)[order], cosg[order]))
            res[name] = (min(vals), max(vals))
            out_rows.append(dict(test=test, t0=t0, N=N, n32=n32, k=k, model=name, N_lo=min(vals), N_hi=max(vals)))
        print(f"    k={k}: " + "; ".join(f"{n.replace('shortDelays','sD').replace('Delays','D')} {lo:.2g}-{hi:.2g}"
                                       for n, (lo, hi) in res.items()))
with open(TRACK / "data" / f"s3c_rates_{pq}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
    w.writeheader()
    w.writerows(out_rows)
print("written data/s3c_rates_%s.csv" % pq)
