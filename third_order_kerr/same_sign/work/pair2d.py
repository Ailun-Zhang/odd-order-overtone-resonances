"""Second-order pair fields of general parents (pmodes keys) on the 2D h.n = 0 basis: h~(x, y), x in {U+, B+} of a,
y in {U+, B+} of b, G'[h~] = -G''[x, y], at W = w_a + w_b, m = m_a + m_b (m4_01.build01 with general labels).
File X_pair_chi%.4f_b%d_N%d_%d_<a>x<b>: pairs (Ua,Ub), (Ua,Bb), (Ba,Ub), (Ba,Bb) for a != b (h2_ab = 2 x plain sum);
(Ua,Ua), (Ua,Ba), (Ba,Ba) for a == b (h2_aa = UU + 2 UB + BB).  Prints the spherical strains of the h2 coefficient.
Usage: python -B pair2d.py chi beta Nt Nth a b"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import os
import json
import time
import numpy as np
import kerr_np as KN
import second as SE
import opcoef as OC
import metric2d as MD
import m4_01 as M01
import pmodes as PM


def labels(a, b):
    if a == b:
        return [("U" + a, "U" + a), ("U" + a, "B" + a), ("B" + a, "B" + a)]
    return [("U" + a, "U" + b), ("U" + a, "B" + b), ("B" + a, "U" + b), ("B" + a, "B" + b)]


def node_work(args):
    chi, r0, th0, W, m, pairs = args
    import jet_acceleration  # noqa: F401
    comps = OC.COMPS
    C = OC.node_coeffs(chi, r0, th0, W, m, comps=comps)
    K = KN.Kerr(chi, r0, th0, 2, height=True)
    tv = MD.tetvals(K)
    CI = np.array([[MD.project(C[d, k], tv) for k in range(len(comps))] for d in range(6)])
    K = KN.Kerr(chi, r0, th0, 4, height=True)
    Kc = KN.Kerr(chi, r0, th0, 4, conj=True, height=True)
    par = {}
    for k in sorted(set(lab[1:] for p in pairs for lab in p)):
        par["U" + k], par["B" + k] = PM.UB(chi, k, K, Kc)
    F = {k: SE.Field(K, *par[k]) for k in par}
    S = [-MD.project(KN.vals(SE.einstein2(K, F[p], F[q])), tv) for p, q in pairs]
    return CI, np.array(S)


def main():
    chi, beta, Nt, Nth, a, b = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
    a, b = sorted((a, b))
    workers = int(os.environ.get("CUBIC_WORKERS", "3"))
    ma, mb = PM.get(chi, a), PM.get(chi, b)
    W, m = ma.w + mb.w, ma.m + mb.m
    pairs = labels(a, b)
    Mt, Mth = int(1.4 * Nt), Nth + 3
    t0 = time.time()
    M01.node_work01 = node_work
    bs, A, Bm, tnode = M01.build01(chi, beta, W, m, pairs, Nt, Nth, Mt, Mth, workers)
    X, res, rank = MD.solve(A, Bm)
    tag = "pair_chi%.4f_b%d_N%d_%d_%sx%s" % (chi, int(beta), Nt, Nth, a, b)
    np.save(MD.DATA / ("X_%s.npy" % tag), X)
    meta = dict(chi=chi, sector="m%d" % m, beta=beta, W=[W.real, W.imag], m=m, Nt=Nt, Nth=Nth, q=[-1] * 6, spin=bs.spin, ph=bs.ph,
                cset="n6", pairs=pairs, lsres=[float(x) for x in res], rank=int(rank), ncol=int(A.shape[1]), keys=[a, b])
    json.dump(meta, open(MD.DATA / ("X_%s.json" % tag), "w"), indent=1)
    print("W = w%s + w%s = %s, m = %d; LS residual %s, rank %d/%d, nodes %.0f s, total %.0f s -> %s" % (
        a, b, np.round(W, 8), m, np.array2string(res, precision=2), rank, A.shape[1], tnode, time.time() - t0, tag), flush=True)
    H = M01.strains(tag, len(pairs), chi, beta, W, m, workers, Ls=(m, m + 1, m + 2))
    mult = [1.0, 2.0, 1.0] if a == b else [2.0, 2.0, 2.0, 2.0]
    tot = sum(c * H[i] for i, c in enumerate(mult))
    for ip, (p, q) in enumerate(pairs):
        print("  pair %s%s: H%d%d %s" % (p, q, m, m, np.round(H[ip, m], 9)))
    print("  coefficient of A_%s A_%s in h2: %s" % (a, b, "  ".join("H%d%d %s" % (L, m, np.round(tot[L], 9)) for L in (m, m + 1, m + 2))))


if __name__ == "__main__":
    main()
