'Checks of a 2D m=0 second-order field (mixed n6 format, q=-1 basis): exact scri strains of each pair from the basis\ncoefficients, H(theta) = -2^{2iW} lim r u_mbmb (same_sign S2), H_L0 = coefficient of -2Y_{L0} (orthonormal), compared with a\n1D reference file (m01d_*.npz, psi4 part); falloff premise (same_sign check_h2): 1/r coefficients of ll, lm, lmb, mmb.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import json
import numpy as np
import metric2d as MD

NAMES = ["ll", "lm", "lmb", "mm", "mbmb", "mmb"]
PAIRS = ["B+U-", "U+B-", "U+U-", "B+B-"]


def main():
    tag, ref = sys.argv[1], sys.argv[2]
    meta = json.load(open(MD.DATA / ("X_%s.json" % tag)))
    X = np.load(MD.DATA / ("X_%s.npy" % tag))
    W = complex(*meta["W"])
    Nt, Nth = meta["Nt"], meta["Nth"]
    d = np.load(MD.DATA / ref)
    Href = d["H"]
    for ip in range(X.shape[1]):
        Xr = X[:, ip].reshape(6, Nt, Nth)
        C = Xr.sum(axis=1)                      # (6, Nth): 1/r coefficients in the sY_j basis (T_i(1) = 1)
        H = -2 ** (2j * W) * C[4]               # mbmb, spin -2, j = 2, 3, ...
        line = "%s: H_L0 (2D) L=2,3,4: %s" % (PAIRS[ip], np.array2string(H[:3], precision=9))
        dH = np.abs(H[:3] - Href[ip, 2:5])
        line += "\n      |2D - 1D ref| L=2,3,4: %s   1/r coeff max |C| ll %.1e lm %.1e lmb %.1e mmb %.1e (mbmb %.1e, mm %.1e)" % (
            np.array2string(dH, precision=1), *[np.abs(C[k]).max() for k in (0, 1, 2, 5, 4, 3)])
        print(line)
    tot2d = 2 * sum(-2 ** (2j * W) * X[:, ip].reshape(6, Nt, Nth).sum(axis=1)[4][:3] for ip in range(X.shape[1]))
    print("2*sum H_L0 (2D) L=2,3,4:", np.array2string(tot2d, precision=10), " 1D ref:", np.array2string(2 * Href.sum(axis=0)[2:5], precision=10))


if __name__ == "__main__":
    main()
