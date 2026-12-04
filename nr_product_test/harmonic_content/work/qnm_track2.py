"""Additional Kerr QNMs for the product regressions (appends to qnm_harmonic_content.csv): (5,4,n), (8,6,0), (4,4,3), (6,6,3), (3,3,2), (4,3,0), (6,5,0)."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv, sys
from pathlib import Path
import numpy as np
WORK = Path(__file__).resolve().parent
CONTINUED_FRACTIONS_DIR = (_RELEASE_ROOT / 'spectrum/continued_fractions')
sys.dont_write_bytecode = True
sys.path.insert(0, str(CONTINUED_FRACTIONS_DIR / "work" / "solver"))
from leaver import solve  # noqa: E402
TARGETS = [0.0, 0.2, 0.4716, 0.6, 0.692085, 0.7, 0.8, 0.9]
SEEDS = {(5, 4, 0): 1.01230 - 0.09487j, (5, 4, 1): 1.00222 - 0.28582j, (8, 6, 0): 1.60619 - 0.09566j,
         (4, 4, 3): 0.73984 - 0.68392j, (6, 6, 3): 1.16327 - 0.67858j, (3, 3, 2): 0.55168 - 0.47909j,
         (4, 3, 0): 0.80918 - 0.09416j, (6, 5, 0): 1.21201 - 0.09527j, (5, 5, 2): 0.98270 - 0.48033j}
grid = np.unique(np.concatenate([np.arange(0, 0.9001, 0.025), TARGETS]))
rows = []
for (l, m, n), seed in SEEDS.items():
    w = seed; A = None
    for chi in grid:
        try:
            w, A = solve(l, m, n, float(chi), w, A_guess=A, N=1800 if chi < 0.85 else 2600)
        except Exception as e:
            print("FAIL", (l, m, n), chi, e); break
        if any(abs(chi - t) < 1e-12 for t in TARGETS):
            rows.append((l, m, n, float(chi), w.real, w.imag))
    print((l, m, n), [f"chi={r[3]:.4f}: {r[4]:.6f}{r[5]:+.6f}i" for r in rows if r[:3] == (l, m, n) and r[3] in (0.0, 0.692085)])
have = set()
with open(WORK / "qnm_harmonic_content.csv") as f:
    for r in csv.DictReader(f):
        have.add((int(r["l"]), int(r["m"]), int(r["n"]), round(float(r["chi"]), 9)))
with open(WORK / "qnm_harmonic_content.csv", "a", newline="") as f:
    wr = csv.writer(f)
    for r in rows:
        if (r[0], r[1], r[2], round(r[3], 9)) not in have:
            wr.writerow(r)
print("appended")
