'(3,2,4) and (3,2,5) at chi* by continuation from Schwarzschild (as acquisition joint_0305.py), appended to qnm_aux.csv.'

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

WORK = Path(__file__).resolve().parent
CONTINUED_FRACTIONS_DIR = (_RELEASE_ROOT / 'spectrum/continued_fractions')
sys.dont_write_bytecode = True
sys.path.insert(0, str(CONTINUED_FRACTIONS_DIR / "work" / "solver"))
from leaver import solve  # noqa: E402

CHI = 0.692085
start = []
for n in (2, 3):
    tab = list(csv.DictReader(open(CONTINUED_FRACTIONS_DIR / "data" / f"qnm_32{n}.csv", encoding="utf-8")))
    row = [r for r in tab if float(r["chi"]) == 0.0][0]
    start.append(complex(float(row["Re"]), float(row["Im"])))
rows = list(csv.DictReader(open(WORK / "qnm_aux.csv", encoding="utf-8")))
for n in (4, 5):
    seed = 2 * start[-1] - start[-2]
    root0, A = solve(3, 2, n, 0, seed, N=3600)
    assert -.35 < (root0 - start[-1]).imag < -.12, root0
    start.append(root0)
    w = root0
    for spin in np.linspace(0, CHI + 1e-4, 61)[1:]:
        new, A = solve(3, 2, n, spin, w, A, N=2200)
        assert abs(new - w) < .035
        w = new
    wp = w
    wc, A = solve(3, 2, n, CHI, wp, A, N=4400, rinv=n + 1)
    wm, _ = solve(3, 2, n, CHI - 1e-4, wc, A, N=4400, rinv=n + 1)
    wpp, _ = solve(3, 2, n, CHI + 1e-4, wc, A, N=4400, rinv=n + 1)
    dw = (wpp - wm) / 2e-4
    print(f"(3,2,{n}): Schwarzschild {root0:.8f}, chi* {wc:.10f}, d/dchi {dw:.6f}")
    rows.append(dict(ell=3, m=2, n=n, seed_re=seed.real, seed_im=seed.imag, w_re=wc.real, w_im=wc.imag,
                     w_h_re=wc.real, w_h_im=wc.imag, dw_h_dchi_re=dw.real, dw_h_dchi_im=dw.imag))
with open(WORK / "qnm_aux.csv", "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    wr.writeheader()
    wr.writerows(rows)
