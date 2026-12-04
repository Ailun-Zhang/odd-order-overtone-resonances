"Kerr QNM frequencies at an arbitrary spin by continuation from the table work/qnm_harmonic_content.csv with continued_fractions's Leaver solver.\nUsage as a module: from qnm_any import qnm_table; W = qnm_table(chi)   (cached in work/qnm_cache_<chi>.csv)"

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

def qnm_table(chi):
    cache = WORK / f"qnm_cache_{chi:.6f}.csv"
    if cache.exists():
        return {(int(r["l"]), int(r["m"]), int(r["n"])): complex(float(r["Re"]), float(r["Im"])) for r in csv.DictReader(open(cache))}
    sys.dont_write_bytecode = True
    if str(CONTINUED_FRACTIONS_DIR / "work" / "solver") not in sys.path:
        sys.path.insert(0, str(CONTINUED_FRACTIONS_DIR / "work" / "solver"))
    from leaver import solve
    tab = {}
    for r in csv.DictReader(open(WORK / "qnm_harmonic_content.csv")):
        tab.setdefault((int(r["l"]), int(r["m"]), int(r["n"])), []).append((float(r["chi"]), complex(float(r["Re"]), float(r["Im"]))))
    out = {}
    for key, pts in tab.items():
        c0, w = min(pts, key=lambda p: abs(p[0] - chi))
        steps = max(1, int(np.ceil(abs(chi - c0) / 0.01)))
        A = None
        try:
            for c in np.linspace(c0, chi, steps + 1)[1:]:
                w, A = solve(key[0], key[1], key[2], float(c), w, A_guess=A, N=1800)
            out[key] = complex(w)
        except Exception as e:
            print("qnm_any: failed", key, e)
    with open(cache, "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["l", "m", "n", "Re", "Im"])
        for (l, m, n), w in sorted(out.items()):
            wr.writerow([l, m, n, repr(w.real), repr(w.imag)])
    return out

if __name__ == "__main__":
    for chi in (0.686442, 0.471626):
        W = qnm_table(chi)
        print(chi, {k: f"{v:.6f}" for k, v in W.items() if k in [(2, 2, 0), (4, 4, 0), (6, 6, 0), (6, 6, 1)]})
