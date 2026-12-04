"""solve2w.py with the low-memory assembly/solve of metric2d_lm (identical LS problem; residuals on sampled rows).
Usage: python -B solve2w_lm.py chi n3 beta_t Nt Nth w1d_tag_target w1d_tag_mirror [wweyl]"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
import sys
import json
import time
import numpy as np
import metric2d as MD
import metric2d_lm as ML
from solve2w import targets, PAIRS, CONJ


def main():
    chi, n3, bt, Nt, Nth = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    tagT, tagM = sys.argv[6], sys.argv[7]
    ww = float(sys.argv[8]) if len(sys.argv) > 8 else 1.0
    md0, md3 = MD.get_mode(chi, 0), MD.get_mode(chi, n3)
    W = md0.w - np.conj(md3.w)
    Mt, Mth = int(1.4 * Nt), Nth + 3
    t0 = time.time()
    bs, AT, Bm, info = ML.build_lm(chi, bt, W, 0, PAIRS, Nt, Nth, Mt, Mth, q=(-1,) * 10, cset="n6", ww=ww,
                                   ucut=float(os.environ.get("MIXED_UCUT2", "0.08")))
    print("assembled %d x %d (%.1f GB), nodes %.0fs" % (AT.shape[1], AT.shape[0], AT.nbytes / 1e9, info["tnode"]), flush=True)
    tcol, thcol, nE = info["tcol"], info["thcol"], info["nE"]
    wT = np.load(MD.DATA / ("w1d_%s.npz" % tagT))
    wM = np.load(MD.DATA / ("w1d_%s.npz" % tagM))
    T4, lips = targets(chi, wT, tcol, thcol, W)
    T4m, lipsm = targets(chi, wM, tcol, thcol, -np.conj(W))
    cols, names = [], []
    for ip in range(4):
        for iL, L in enumerate(lips):
            iLm = lipsm.index(-L)
            t4 = T4[ip, iL].reshape(-1)
            t4b = np.conj(T4m[CONJ[ip], iLm]).reshape(-1)
            cols.append(np.concatenate([Bm[:, ip], ww * t4, ww * t4b]))
            names.append((ip, L))
    Bfull = np.array(cols).T
    ncolA = AT.shape[0]
    X, res, eres, rank = ML.solve_lm(AT, Bfull, nE)
    del AT
    print("LS res (sampled rows)", np.array2string(res, precision=2), "rank %d/%d, %.0fs" % (rank, ncolA, time.time() - t0))
    print("Einstein-row residual per column (sampled)", np.array2string(eres, precision=2))
    for iL, L in enumerate(lips):
        sel = [k for k, n in enumerate(names) if n[1] == L]
        Xl = X[:, sel]
        tag = "n6w_m0_n%d_chi%.4f_b%d_N%d_%d_lip%d%s" % (n3, chi, int(bt), Nt, Nth, int(L), os.environ.get("MIXED_TAG2", ""))
        np.save(MD.DATA / ("X_%s.npy" % tag), Xl)
        meta = dict(chi=chi, sector="m0", n3=n3, beta=bt, W=[W.real, W.imag], m=0, Nt=Nt, Nth=Nth, q=[-1] * bs.nc,
                    spin=bs.spin, ph=bs.ph, cset="n6", pairs=PAIRS, lip=L, lsres=[float(res[k]) for k in sel],
                    eres=[float(eres[k]) for k in sel], rank=int(rank), ncol=ncolA, w1d=[tagT, tagM], lowmem=True)
        json.dump(meta, open(MD.DATA / ("X_%s.json" % tag), "w"), indent=1)
        print("saved", tag)


if __name__ == "__main__":
    main()
