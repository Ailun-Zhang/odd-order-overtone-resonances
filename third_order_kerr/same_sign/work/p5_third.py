"""P5 step 2: chi=0 cubic source of the I0 I0 conj(I1) (00c1) helicity channels on the third_solver grid (mixed third.node,
S3 = -2(G''[x1,h~23] + G''[x2,h~13] + G''[x3,h~12]) - 3 G'''), then the third-order solve and z.
Target (one_overtone, RWZ with Bondi-frame contact terms; KY Fig. 3 agrees to 2.3e-9): z = 0.0340058715+0.0106717167i."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import os
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import json
import teuk as TK
import kerr_np as KN
import parents as PA
import basis2d as B2
import third_solver as TS
import metric2d as MD
import tensor_vertex as T3

CHANNELS = [("U+", "U+", "U-"), ("U+", "U+", "B-"), ("U+", "B+", "U-"), ("U+", "B+", "B-"), ("B+", "B+", "U-"), ("B+", "B+", "B-")]
_CACHE = {}


def load2(tag):
    if tag in _CACHE:
        return _CACHE[tag]
    meta = json.load(open(MD.DATA / ("X_%s.json" % tag)))
    X = np.load(MD.DATA / ("X_%s.npy" % tag))
    bs = B2.Basis(meta["chi"], meta["beta"], complex(*meta["W"]), meta["m"], meta["Nt"], meta["Nth"], tuple(meta["q"]),
                  spin=meta["spin"], ph=meta["ph"])
    bs.cset = meta["cset"]
    _CACHE[tag] = (bs, X, meta)
    return _CACHE[tag]


def node(args):
    """Q = Sigma 2 rho^-4 T4[S3/8pi] for the six channels at one node; S3 by vertex channel_source (= mixed source)."""
    chi, n3, r0, th0, tag0, tag4, beta = args
    N = 6
    md0, md3 = MD.get_mode(chi, 0), MD.get_mode(chi, n3)
    K = KN.Kerr(chi, r0, th0, N, height=True)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=True)
    p0 = PA.four(md0, K, Kc)
    p3 = PA.four(md3, K, Kc) if n3 != 0 else p0
    par = {"U+": p0["U+"], "B+": p0["B+"], "U-": p3["U-"], "B-": p3["B-"]}
    h2 = {}
    for tag in (tag0, tag4):
        bs, X, meta = load2(tag)
        for ip, (p, q) in enumerate(meta["pairs"]):
            Kh, hj = MD.field_jets(bs, X[:, ip], r0, th0, N)
            h2[(p, q)] = h2[(q, p)] = (hj, bs.W, bs.m)
    out = []
    for (x1, x2, x3) in CHANNELS:
        S = T3.channel_source(K, par[x1], par[x2], par[x3], h2[(x2, x3)], h2[(x1, x3)], h2[(x1, x2)], n=2)
        W3 = par[x1][1] + par[x2][1] + par[x3][1]
        m3 = par[x1][2] + par[x2][2] + par[x3][2]
        T4 = TK.T4_np(K, [[x * (1.0 / (8 * np.pi)) for x in row] for row in S], W3, m3)
        out.append((K.Sig * 2 * (K.rho ** -4) * T4).val)
    return out

ZREF = 0.0340058715 + 0.0106717167j
MULT = {"UUU": 1, "UUB": 1, "UBU": 2, "UBB": 2, "BBU": 1, "BBB": 1}


def main():
    N, nth, tag0, tag4 = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    beta = float(sys.argv[5]) if len(sys.argv) > 5 else -88.0
    chi, n3 = 0.0, 1
    workers = int(os.environ.get("CUBIC_WORKERS", "3"))
    gr = TS.Grid(chi, beta, N, nth)
    fn = MD.DATA / ("Q_p5_00c1_chi%.4f_b%d_N%d_th%d_%s.npz" % (chi, int(beta), N, nth, tag0))
    if fn.exists():
        Q = np.load(fn)["Q"]
        print("loaded", fn.name, flush=True)
    else:
        t0 = time.time()
        jobs = [(chi, n3, r0, t_, tag0, tag4, beta) for r0 in gr.radii() for t_ in gr.th]
        with ProcessPoolExecutor(workers) as ex:
            vals = list(ex.map(node, jobs, chunksize=1))
        Q = np.array(vals).reshape(len(gr.radii()), nth, len(CHANNELS))
        np.savez(fn, Q=Q, radii=gr.radii(), th=gr.th)
        print("source nodes: %d in %.0f s" % (len(jobs), time.time() - t0), flush=True)
    md0, md3 = MD.get_mode(chi, 0), MD.get_mode(chi, n3)
    W3 = 2 * md0.w - np.conj(md3.w)
    H, det = TS.solve(gr, W3, 2, Q, lmax=6, return_details=True)
    z = 0
    for ic, ch in enumerate(CHANNELS):
        key = "".join(c[0] for c in ch)
        z = z + MULT[key] * H[ic, 2]
        print("  %s x%d  H22 %s  H32 %s  dH_fit %.1e  |g|scri %s" % (key, MULT[key], np.round(H[ic, 2], 10), np.round(H[ic, 3], 10),
              det['dH_fit'][ic], np.array2string(det['gscri'][2][:, ic], precision=2)))
    print("z(00c1, chi=0) = %s   one_overtone/KY %s   |diff| %.2e  rel %.2e" % (np.round(z, 10), ZREF, abs(z - ZREF), abs(z - ZREF) / abs(ZREF)))


if __name__ == "__main__":
    main()
