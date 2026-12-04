"""Production 2D second-order solve with metadata.  Usage: python -B solve2.py chi sector n3 beta Nt Nth [q cset]
sector m0: pairs (x in U+,B+ of n=0) x (y in U-,B- of overtone n3), W = w0 - conj(w_n3); m4: UU, UB, BB at 2 w0."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import json
import time
import numpy as np
import metric2d as MD


def main():
    chi, sector, n3, beta, Nt, Nth = float(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    q = int(sys.argv[7]) if len(sys.argv) > 7 else -1
    cset = sys.argv[8] if len(sys.argv) > 8 else "n6"
    md0, md3 = MD.get_mode(chi, 0), MD.get_mode(chi, n3)
    if sector == "m0":
        W, m = md0.w - np.conj(md3.w), 0
        pairs = [("B+", "U-"), ("U+", "B-"), ("U+", "U-"), ("B+", "B-")]
    else:
        W, m, n3 = 2 * md0.w, 4, 0
        pairs = [("U+", "U+"), ("U+", "B+"), ("B+", "B+")]
    Mt, Mth = int(1.4 * Nt), Nth + 3
    t0 = time.time()
    os_ = __import__("os")
    if Nt * Nth >= int(os_.environ.get("MIXED_LM_MIN4", "1500")) or os_.environ.get("MIXED_LSDRIVER", "gelsy") != "gelsy":
        import metric2d_lm as ML   # same LS problem, low-memory assembly/solve (no Weyl rows here)
        bs, AT, Bm, info = ML.build_lm(chi, beta, W, m, pairs, Nt, Nth, Mt, Mth, q=(q,) * 10, cset=cset, nmode=n3,
                                       ucut=float(os_.environ.get("MIXED_UCUT2", "0.08")), weyl=False)
        ncolA = AT.shape[0]
        X, res, eres, rank = ML.solve_lm(AT, Bm, info["nE"])
        del AT
        A = np.empty((0, ncolA))   # only its column count is used below
    else:
        bs, A, Bm, info = MD.build(chi, beta, W, m, pairs, Nt, Nth, Mt, Mth, q=(q,) * 10, cset=cset, nmode=n3, ucut=float(__import__("os").environ.get("MIXED_UCUT2", "0.08")))
        X, res, rank = MD.solve(A, Bm)
    tag = "%s_%s_n%d_chi%.4f_b%d_N%d_%d%s" % (cset, sector, n3, chi, int(beta), Nt, Nth, __import__("os").environ.get("MIXED_TAG2", ""))
    np.save(MD.DATA / ("X_%s.npy" % tag), X)
    meta = dict(chi=chi, sector=sector, n3=n3, beta=beta, W=[W.real, W.imag], m=m, Nt=Nt, Nth=Nth, q=[q] * bs.nc,
                spin=bs.spin, ph=bs.ph, cset=cset, pairs=pairs, lsres=list(res), rank=int(rank), ncol=A.shape[1])
    json.dump(meta, open(MD.DATA / ("X_%s.json" % tag), "w"), indent=1)
    print("%s: LS res %s rank %d/%d  %.0fs" % (tag, np.array2string(res, precision=2), rank, A.shape[1], time.time() - t0))


if __name__ == "__main__":
    main()
