'Auxiliary QNMs at chi* for the content tests: mirror modes -conj(omega_{2,-2,n}) and (3,2,n), n = 0..3.'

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
rows = []
for ell, m in [(2, -2), (3, 2)]:
    for n in range(4):
        tab = list(csv.DictReader(open(CONTINUED_FRACTIONS_DIR / "data" / f"qnm_{ell}{m}{n}.csv", encoding="utf-8")))
        xs = np.array([float(r["chi"]) for r in tab])
        ws = np.array([complex(float(r["Re"]), float(r["Im"])) for r in tab])
        seed = complex(np.interp(CHI, xs, ws.real), np.interp(CHI, xs, ws.imag))
        out = {}
        for c in (CHI - 1e-4, CHI, CHI + 1e-4):
            w, A = solve(ell, m, n, c, seed, N=2400)
            out[c] = complex(w)
        w0 = out[CHI]
        dw = (out[CHI + 1e-4] - out[CHI - 1e-4]) / 2e-4
        if m < 0:                                   # mirror mode as it appears in h_{22}: -conj(omega)
            w_h, dw_h = -np.conj(w0), -np.conj(dw)
        else:
            w_h, dw_h = w0, dw
        rows.append(dict(ell=ell, m=m, n=n, seed_re=seed.real, seed_im=seed.imag, w_re=w0.real, w_im=w0.imag,
                         w_h_re=w_h.real, w_h_im=w_h.imag, dw_h_dchi_re=dw_h.real, dw_h_dchi_im=dw_h.imag))
        print(f"({ell},{m},{n}): omega = {w0:.10f} (seed {seed:.6f}); in h22: {w_h:.10f}, d/dchi {dw_h:.6f}")
with open(WORK / "qnm_aux.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
