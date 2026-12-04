'Example eval.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import json
import numpy as np
import basis2d as B2
import metric2d as MD
import kerr_np as KN
import teuk as TK
import m4lib as L


def load(npy_path, json_path):
    """Rebuild the basis and the coefficient array (identical to mixed third.py load2)."""
    meta = json.load(open(json_path))
    X = np.load(npy_path)
    bs = B2.Basis(meta["chi"], meta["beta"], complex(*meta["W"]), meta["m"], meta["Nt"], meta["Nth"], tuple(meta["q"]),
                  spin=meta["spin"], ph=meta["ph"])
    bs.cset = meta["cset"]
    return bs, X, meta


if __name__ == "__main__":
    tag = sys.argv[1]
    tt = float(sys.argv[2]) if len(sys.argv) > 2 else 0.42
    th0 = float(sys.argv[3]) if len(sys.argv) > 3 else 1.3
    bs, X, meta = load(L.DATA / ("X_%s.npy" % tag), L.DATA / ("X_%s.json" % tag))
    r0 = bs.r_of_t(tt)                       # node on the solution's own contour
    S = L.source_tet(bs.chi, r0, th0)         # -G''[x,y] tetrad comps for the three pairs (parents at jet order 4)
    for ip, (p, q) in enumerate(meta["pairs"]):
        K, h = MD.field_jets(bs, X[:, ip], r0, th0, 6)   # h[a][b]: Jet, lower BL indices, height factor removed, order 6
        G, _ = TK.einstein1_jets(K, h, bs.W, bs.m)        # K = Kerr(chi, r0, th0, 6, height=True) -> derivatives d_r + iW h'
        lhs = MD.project(KN.vals(G), MD.tetvals(K))
        print("%s%s at t=%.3f th=%.3f (r=%s): h_tt jet c[0:2,0:2] = %s;  |G'[h~]-S|/|S| = %.2e" % (
            p, q, tt, th0, np.round(r0, 4), np.array2string(h[0][0].c[:2, :2], precision=4),
            np.abs(lhs - S[ip]).max() / np.abs(S[ip]).max()))
