"""m=4 second-order pair fields for overtones (na, nb): h~(x, y), x in {U+, B+} of na, y in {U+, B+} of nb, G'[h~] = -G''[x,y],
at W = w_na + w_nb, h.n=0 gauge, 2D least squares (m4_01.build01 with general labels).
File X_m4p_chi%.4f_b%d_N%d_%d_n<na><nb>: pairs (Ua,Ub), (Ua,Bb), (Ba,Ub), (Ba,Bb) for na != nb (h~_ab = plain sum);
(Ua,Ua), (Ua,Ba), (Ba,Ba) for na == nb (h~_aa = UU + 2 UB + BB).  Coefficient in h2: A_a A_b (2 h~_ab) or A_a^2 h~_aa.
Usage: python -B m4_pairs.py chi beta Nt Nth na nb"""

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
from concurrent.futures import ProcessPoolExecutor
import kerr_np as KN
import parents as PA
import second as SE
import opcoef as OC
import metric2d as MD
import m4_01 as M01


def labels(na, nb):
    if na == nb:
        return [("U%d" % na, "U%d" % na), ("U%d" % na, "B%d" % na), ("B%d" % na, "B%d" % na)]
    return [("U%d" % na, "U%d" % nb), ("U%d" % na, "B%d" % nb), ("B%d" % na, "U%d" % nb), ("B%d" % na, "B%d" % nb)]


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
    ns = sorted(set(int(l[1:]) for p in pairs for l in p))
    par = {}
    for n in ns:
        pn = PA.four(MD.get_mode(chi, n), K, Kc)
        par["U%d" % n], par["B%d" % n] = pn["U+"], pn["B+"]
    F = {k: SE.Field(K, *par[k]) for k in par}
    S = [-MD.project(KN.vals(SE.einstein2(K, F[p], F[q])), tv) for p, q in pairs]
    return CI, np.array(S)


def main():
    chi, beta, Nt, Nth, na, nb = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    workers = int(os.environ.get("CUBIC_WORKERS", "3"))
    W, m = MD.get_mode(chi, na).w + MD.get_mode(chi, nb).w, 4
    pairs = labels(na, nb)
    Mt, Mth = int(1.4 * Nt), Nth + 3
    t0 = time.time()
    M01.node_work01 = node_work            # build01 maps node_work01 over the collocation nodes
    bs, A, Bm, tnode = M01.build01(chi, beta, W, m, pairs, Nt, Nth, Mt, Mth, workers)
    X, res, rank = MD.solve(A, Bm)
    tag = "m4p_chi%.4f_b%d_N%d_%d_n%d%d" % (chi, int(beta), Nt, Nth, na, nb)
    np.save(MD.DATA / ("X_%s.npy" % tag), X)
    meta = dict(chi=chi, sector="m4", beta=beta, W=[W.real, W.imag], m=m, Nt=Nt, Nth=Nth, q=[-1] * 6, spin=bs.spin, ph=bs.ph,
                cset="n6", pairs=pairs, lsres=[float(x) for x in res], rank=int(rank), ncol=int(A.shape[1]), na=na, nb=nb)
    json.dump(meta, open(MD.DATA / ("X_%s.json" % tag), "w"), indent=1)
    print("W = w%d + w%d = %s; LS residual %s, rank %d/%d, nodes %.0f s, total %.0f s -> %s" % (
        na, nb, np.round(W, 8), np.array2string(res, precision=2), rank, A.shape[1], tnode, time.time() - t0, tag), flush=True)
    H = M01.strains(tag, len(pairs), chi, beta, W, m, workers)
    mult = [1.0, 2.0, 1.0] if na == nb else [2.0, 2.0, 2.0, 2.0]
    tot = sum(c * H[i] for i, c in enumerate(mult))
    for ip, (p, q) in enumerate(pairs):
        print("  pair %s%s: H44 %s" % (p, q, np.round(H[ip, 4], 9)))
    print("  coefficient of A%d A%d in h2: H44 %s  H54 %s  H64 %s" % (na, nb, np.round(tot[4], 9), np.round(tot[5], 9), np.round(tot[6], 9)))


if __name__ == "__main__":
    main()
