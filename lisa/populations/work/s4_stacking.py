'S4 stacking.'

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
C = float(sys.argv[2]) if len(sys.argv) > 2 else 2.5
sys.stdout.reconfigure(encoding="utf-8")
X0, XD, Y2, YD = 552.5, 791.5, 388.5, 370.25
XL, XR, YT, YB = 557, 3476, 123, 1931
COLS = {"HS-noSN-shortDelays": (218, 165, 32), "HS-SN-shortDelays": (165, 42, 42), "HS-noSN-Delays": (255, 0, 0),
        "HS-SN-Delays": (255, 140, 0), "LS-noSN-shortDelays": (135, 206, 235)}
im = np.asarray(Image.open(TRACK / "data" / "s3_figs" / "bhagwat22_fig2_lisa.png").convert("RGB")).astype(float)
GRID = np.logspace(np.log10(100), np.log10(4900), 160)
CURVES = {}
for name, col in COLS.items():
    m = np.sqrt(((im - np.array(col)) ** 2).sum(axis=2)) < 40
    m[:, :XL] = m[:, XR:] = False
    m[:YT, :] = m[YB:, :] = False
    vals = []
    for r in GRID:
        pc = int(round(X0 + XD * np.log10(r)))
        rows = np.where(m[:, max(XL, pc - 4):min(XR, pc + 5)].any(axis=1))[0]
        if rows.size == 0:
            vals.append(np.nan)
            continue
        cl = max(np.split(rows, np.where(np.diff(rows) > 25)[0] + 1), key=len)
        vals.append(10 ** (2 - (0.5 * (cl.min() + cl.max()) - Y2) / YD))
    v = np.array(vals)
    for i in range(1, len(v)):
        if np.isnan(v[i]) or v[i] > v[i - 1]:
            v[i] = v[i - 1]
    CURVES[name] = v
rows = list(csv.DictReader(open(TRACK / "data" / f"s2c_lisa_incl_M1e+06_{pq}_n64.csv", encoding="utf-8")))
groups = defaultdict(list)
for r in rows:
    groups[(r["test"], int(r["t0"]), int(r["N"]), int(r["n32"]), float(r["inc"]))].append(
        float(r["rho_star"]) / float(r["rho_fo_ratio"]))
configs = sorted({k[:4] for k in groups})
incs = sorted({k[4] for k in groups})
cosg = np.cos(np.radians(incs))
order = np.argsort(cosg)
mid = np.sqrt(GRID[1:] * GRID[:-1])
print(f"stacked Z (noise only, known template, real kappa) per yr and over 4 yr; pattern {pq}, c = {C}")
for cfg in configs:
    if cfg[3] not in (3, 4) or cfg[1] != 3:
        continue
    out = []
    for name, v in CURVES.items():
        dN = -np.diff(v)
        z2lo, z2hi = [], []
        for inc in incs:
            inv2 = np.mean([1 / t ** 2 for t in groups[cfg + (inc,)]])          # < 1/rho*_fo^2 > over sky
            body = (C ** 2) * inv2 * np.sum(mid ** 2 * dN)
            edge = (C ** 2) * inv2 * v[-1] * GRID[-1] ** 2
            z2lo.append(body + edge)
            z2hi.append(body + 5 * edge)
        lo = np.trapezoid(np.array(z2lo)[order], cosg[order])
        hi = np.trapezoid(np.array(z2hi)[order], cosg[order])
        yrs = 9 / hi, 9 / lo
        out.append(f"{name.replace('shortDelays','sD').replace('Delays','D')}: Z(1yr) {np.sqrt(lo):.2f}-{np.sqrt(hi):.2f},"
                   f" Z(4yr) {np.sqrt(4*lo):.2f}-{np.sqrt(4*hi):.2f}, yrs to Z=3 {yrs[0]:.0f}-{yrs[1]:.0f}")
    print(f" [{cfg[0]}] t0={cfg[1]} N={cfg[2]} n32={cfg[3]}:")
    for line in out:
        print("    " + line)
