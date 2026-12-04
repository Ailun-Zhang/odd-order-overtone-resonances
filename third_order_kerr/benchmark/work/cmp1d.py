"""Compare 1D m=0 solutions (m01d_*.npz) across contours / resolutions: horizon values f_l(0), strains H_L0 per pair,
Chebyshev tail of f_l(t) (resolution indicator).  Usage: python -B cmp1d.py ref.npz other1.npz [other2.npz ...]"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import numpy as np
import metric2d as MD

PAIRS = ["B+U-", "U+B-", "U+U-", "B+B-"]


def load(fn):
    return np.load(MD.DATA / fn)


def chebtail(F):
    """max |Chebyshev coefficient| over the last 5 modes / max overall, per column (F at Chebyshev-Gauss nodes)."""
    N = F.shape[0]
    j = np.arange(N)
    x = np.cos((2 * j + 1) * np.pi / (2 * N))[::-1]
    T = np.cos(np.outer(np.arccos(x), np.arange(N)))
    c = np.linalg.solve(T, F)
    return np.abs(c[-5:]).max(axis=0) / np.abs(c).max(axis=0)


def main():
    ref = load(sys.argv[1])
    print("ref %s: beta %g N %d" % (sys.argv[1], float(ref["beta"]), int(ref["N"])))
    lmax = int(ref["lmax"])
    for l in range(2, min(lmax, 6) + 1):
        print(" l=%d ref f0 %s  cheb tail %s" % (l, np.array2string(ref["f0_%d" % l], precision=9),
              np.array2string(chebtail(ref["F_%d" % l]), precision=1)))
    for fn in sys.argv[2:]:
        d = load(fn)
        print("vs %s: beta %g N %d" % (fn, float(d["beta"]), int(d["N"])))
        for l in range(2, min(lmax, 6) + 1):
            df = np.abs(d["f0_%d" % l] - ref["f0_%d" % l]) / np.maximum(np.abs(ref["f0_%d" % l]), 1e-300)
            print("  l=%d |df0|/|f0| per pair %s   cheb tail %s" % (l, np.array2string(df, precision=1),
                  np.array2string(chebtail(d["F_%d" % l]), precision=1)))
        dH = np.abs(d["H"] - ref["H"])
        for ip, p in enumerate(PAIRS):
            print("  %s |dH_L0| L=2..5: %s   H20 %s" % (p, np.array2string(dH[ip, 2:6], precision=1), np.round(d["H"][ip, 2], 10)))


if __name__ == "__main__":
    main()
