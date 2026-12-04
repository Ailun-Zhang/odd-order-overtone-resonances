"""Structured solves on a saved n6 build: h~(UU) restricted to the tetrad comps (ll, lmb, mbmb) and h~(BB) to (ll, lm, mm)
(the components their sources have), all 10 Einstein equations kept as rows; UB from the full 6-component solve.
Writes data/X_n6s_<rest of tag>.npy/.json in the standard n6 layout (zero padding), loadable exactly like the n6 files.
Usage: python -B m4struct.py TAG_n6   (needs data/nodes_<TAG>.npz from m4solve.py)"""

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
import scipy.linalg as sl
import m4lib as L

COMPS = ["ll", "lm", "lmb", "mm", "mbmb", "mmb"]
SUB = {0: [0, 2, 4], 2: [0, 1, 3]}          # pair index -> allowed component indices (UU: ll, lmb, mbmb; BB: ll, lm, mm)


def main():
    tag = sys.argv[1]
    t0 = time.time()
    bs, A, Bm, info = L.assemble_from_nodes(L.DATA / ("nodes_%s.npz" % tag))
    Nt, Nth = bs.Nt, bs.Nth
    nb = Nt * Nth
    rs = np.linalg.norm(A, axis=1); rs[rs == 0] = 1
    A /= rs[:, None]
    B = Bm / rs[:, None]
    cs = np.linalg.norm(A, axis=0); cs[cs == 0] = 1
    A /= cs[None, :]
    Y, _, rank, _ = sl.lstsq(A, B, cond=1e-13, lapack_driver='gelsy')
    res_full = np.linalg.norm(A @ Y - B, axis=0) / np.linalg.norm(B, axis=0)
    Xfull = Y / cs[:, None]
    X0 = np.load(L.DATA / ("X_%s.npy" % tag))
    print("%s: rebuilt A %s in %.0fs; full solve reproduces stored X to %.1e (rel); LS res full %s" % (
        tag, A.shape, time.time() - t0, np.abs(Xfull - X0).max() / np.abs(X0).max(), np.array2string(res_full, precision=2)))
    Xs = Xfull.copy()
    res_s = res_full.copy()
    ranks = {}
    for ip, ks in SUB.items():
        cols = np.concatenate([np.arange(k * nb, (k + 1) * nb) for k in ks])
        As = A[:, cols]
        y, _, rk, _ = sl.lstsq(As, B[:, ip], cond=1e-13, lapack_driver='gelsy')
        res_s[ip] = np.linalg.norm(As @ y - B[:, ip]) / np.linalg.norm(B[:, ip])
        x = np.zeros(A.shape[1], complex)
        x[cols] = y / cs[cols]
        Xs[:, ip] = x
        ranks[ip] = int(rk)
        dfull = Xfull[:, ip].reshape(6, Nt, Nth)
        print("  %s structured (%s): LS res %.2e (full 6-comp %.2e), rank %d/%d; |X_full(other comps)|/|X| = %.1e;"
              " |X_s - X_full|/|X| = %.1e" % (L.PAIRS[ip][0] + L.PAIRS[ip][1], ",".join(COMPS[k] for k in ks), res_s[ip],
                                              res_full[ip], rk, len(cols),
                                              np.abs(np.delete(dfull, ks, axis=0)).max() / np.abs(dfull).max(),
                                              np.abs(x - Xfull[:, ip]).max() / np.abs(Xfull[:, ip]).max()), flush=True)
    stag = "n6s" + tag[2:]
    np.save(L.DATA / ("X_%s.npy" % stag), Xs)
    meta = json.load(open(L.DATA / ("X_%s.json" % tag)))
    meta.update(lsres=[float(x) for x in res_s], lsres_full6=[float(x) for x in res_full],
                structured="UU restricted to tetrad comps (ll, lmb, mbmb), BB to (ll, lm, mm) [zero-padded n6 layout]; "
                           "UB = full 6-component solve; all 10 Einstein equations as LS rows",
                rank_struct={str(k): v for k, v in ranks.items()}, source_build=tag)
    meta["cset"] = "n6"            # evaluation layout is plain n6
    json.dump(meta, open(L.DATA / ("X_%s.json" % stag), "w"), indent=1)
    print("saved X_%s  [%.0fs]" % (stag, time.time() - t0))


if __name__ == "__main__":
    main()
