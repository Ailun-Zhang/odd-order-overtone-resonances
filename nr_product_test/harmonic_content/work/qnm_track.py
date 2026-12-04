'Qnm track.'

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
# Schwarzschild seeds (Leaver/WKB values, refined by the solver at chi = 0)
SEEDS = {
    (2, 2, 0): 0.37367 - 0.08896j, (2, 2, 1): 0.34671 - 0.27391j, (2, 2, 2): 0.30105 - 0.47828j,
    (2, -2, 0): 0.37367 - 0.08896j, (3, 2, 0): 0.59944 - 0.09270j, (3, 2, 1): 0.58264 - 0.28130j,
    (3, 3, 0): 0.59944 - 0.09270j, (3, 3, 1): 0.58264 - 0.28130j,
    (4, 4, 0): 0.80918 - 0.09416j, (4, 4, 1): 0.79663 - 0.28433j, (4, 4, 2): 0.77271 - 0.47991j,
    (6, 6, 0): 1.21201 - 0.09527j, (6, 6, 1): 1.20357 - 0.28665j, (6, 6, 2): 1.18707 - 0.48056j,
    (7, 6, 0): 1.41274 - 0.09551j, (7, 6, 1): 1.40547 - 0.28718j, (7, 6, 2): 1.39117 - 0.48083j,
    (5, 5, 0): 1.01230 - 0.09487j, (5, 5, 1): 1.00222 - 0.28582j,
}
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
    print((l, m, n), "chi=0:", [f"{r[4]:.6f}{r[5]:+.6f}i" for r in rows if r[:3] == (l, m, n) and r[3] == 0.0],
          "chi*=0.692085:", [f"{r[4]:.6f}{r[5]:+.6f}i" for r in rows if r[:3] == (l, m, n) and abs(r[3] - 0.692085) < 1e-9])
with open(WORK / "qnm_harmonic_content.csv", "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["l", "m", "n", "chi", "Re", "Im"]); wr.writerows(rows)
print("wrote", len(rows), "rows")
