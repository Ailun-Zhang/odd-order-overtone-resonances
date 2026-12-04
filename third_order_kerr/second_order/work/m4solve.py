"Production 2D solve of the m = 4 second-order metrics h~_xy (pairs U+U+, U+B+, B+B+; G'[h~] = -G''[x,y]) at W = 2 w0."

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
import m4lib as L


def main():
    chi, beta, Nt, Nth = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    cset = sys.argv[5] if len(sys.argv) > 5 else "n6"
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    ucut = float(sys.argv[7]) if len(sys.argv) > 7 else 0.08
    t0 = time.time()
    tag = L.tag_of(chi, beta, Nt, Nth, cset, ucut)
    bs, A, Bm, info = L.build(chi, beta, Nt, Nth, cset=cset, workers=workers, ucut=ucut,
                              save_nodes=L.DATA / ("nodes_%s.npz" % tag))
    t1 = time.time()
    shape = A.shape
    X, res, rank = L.solve(A, Bm)
    del A
    t2 = time.time()
    np.save(L.DATA / ("X_%s.npy" % tag), X)
    W = info["W"]
    meta = dict(chi=chi, sector="m4", n3=0, beta=beta, W=[W.real, W.imag], m=4, Nt=Nt, Nth=Nth, q=list(bs.q),
                spin=bs.spin, ph=bs.ph, cset=cset, pairs=L.PAIRS, lsres=[float(x) for x in res], rank=int(rank),
                ncol=shape[1], nrow=shape[0], Mt=info["Mt"], Mth=info["Mth"], tc=float(info["tc"]), ucut=ucut,
                normalization="G'[h~_xy] = -G''[x,y] (symmetric bilinear G'' of scoping second.py); E E = UU + 2 UB + BB",
                gauge="h.n=0 (Kinnersley n)" if cset == "n6" else "none (10 components, LS min-norm in gauge directions)",
                height="exp(i W (r + 2 log r)) factored out; use kerr_np.Kerr(..., height=True)",
                t_build=t1 - t0, t_nodes=info["tnode"], t_solve=t2 - t1)
    json.dump(meta, open(L.DATA / ("X_%s.json" % tag), "w"), indent=1)
    print("%s: A %s, nodes %.0fs, build %.0fs, solve %.0fs, rank %d/%d, tc=%.4f" % (
        tag, shape, info["tnode"], t1 - t0, t2 - t1, rank, shape[1], info["tc"]))
    print("LS relative residual per pair (UU, UB, BB):", np.array2string(res, precision=2), flush=True)


if __name__ == "__main__":
    main()
