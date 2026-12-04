'Same-sign cubic coupling of a general monomial of parents (pmodes keys, e.g. 220 220 320) -> spherical (L, m3) strains'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import os
import time
from itertools import permutations
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import teuk as TK
import kerr_np as KN
import third_solver as TS
import metric2d as MD
import tensor_vertex as T3
import run66 as R66
import pmodes as PM

SECOND_ORDER_DIR = str((_RELEASE_ROOT / 'third_order_kerr/second_order') / "data")


def pair_tag(chi, a, b, tag00, N2, Nth2):
    a, b = sorted((a, b))
    if (a, b) == ("220", "220"):
        return tag00, SECOND_ORDER_DIR
    old = {("220", "221"): "m4_01_chi%.4f_b-50_N%d_%d" % (chi, N2, Nth2),
           ("221", "221"): "m4p_chi%.4f_b-50_N%d_%d_n11" % (chi, N2, Nth2),
           ("220", "222"): "m4p_chi%.4f_b-50_N%d_%d_n02" % (chi, N2, Nth2)}
    if (a, b) in old and os.path.exists(MD.DATA / ("X_%s.json" % old[(a, b)])):
        return old[(a, b)], str(MD.DATA)
    return "pair_chi%.4f_b-50_N%d_%d_%sx%s" % (chi, N2, Nth2, a, b), str(MD.DATA)


def structure(M):
    c = len(set(permutations(M)))
    singles = []
    for a in sorted(set(M)):
        rest = list(M)
        rest.remove(a)
        singles.append((a, tuple(sorted(rest))))
    return c, singles


def h2_field(chi, a, b, r0, th0, N, tag00, N2, Nth2):
    tag, d = pair_tag(chi, a, b, tag00, N2, Nth2)
    bs, X, meta = R66.load2(tag, d)
    h = None
    for ip, (p, q) in enumerate(meta["pairs"]):
        Kh, hj = MD.field_jets(bs, X[:, ip], r0, th0, N)
        cfac = (1.0 if p[0] == q[0] else 2.0) if a == b else 2.0
        h = [[x * cfac for x in row] for row in hj] if h is None else [[h[i][j] + hj[i][j] * cfac for j in range(4)] for i in range(4)]
    return (h, bs.W, bs.m)


def node(args):
    chi, r0, th0, M, tag00, N2, Nth2 = args
    import jet_acceleration  # noqa: F401
    N = 6
    K = KN.Kerr(chi, r0, th0, N, height=True)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=True)
    E = {k: PM.E(chi, k, K, Kc) for k in sorted(set(M))}
    c, singles = structure(M)
    W3, m3 = sum(E[k][1] for k in M), sum(E[k][2] for k in M)
    parts = [(T3.einstein3(K, E[M[0]], E[M[1]], E[M[2]], n=2), -float(c))]
    for a, (b, d) in singles:
        parts.append((T3.einstein2(K, E[a], h2_field(chi, b, d, r0, th0, N, tag00, N2, Nth2), n=2), -2.0))
    out = []
    for T, cc in parts:
        T = [[x * (cc / (8 * np.pi)) for x in row] for row in T]
        out.append((K.Sig * 2 * (K.rho ** -4) * TK.T4_np(K, T, W3, m3)).val)
    while len(out) < 3:
        out.append(0j)
    return out


def main():
    chi, beta, N, nth = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    M = tuple(sorted(sys.argv[5:8]))
    tag00, N2, Nth2 = sys.argv[8], int(sys.argv[9]), int(sys.argv[10])
    workers = int(os.environ.get("CUBIC_WORKERS", "3"))
    W3, m3 = sum(PM.get(chi, k).w for k in M), sum(PM.get(chi, k).m for k in M)
    gr = TS.Grid(chi, beta, N, nth)
    lab = "x".join(M)
    fn = MD.DATA / ("Qgen_%s_chi%.4f_b%d_N%d_th%d_N2%d_%d.npz" % (lab, chi, int(beta), N, nth, N2, Nth2))
    if fn.exists():
        Q = np.load(fn)["Q"]
    else:
        t0 = time.time()
        jobs = [(chi, r0, t_, M, tag00, N2, Nth2) for r0 in gr.radii() for t_ in gr.th]
        with ProcessPoolExecutor(workers) as ex:
            vals = list(ex.map(node, jobs, chunksize=2))
        Q = np.array(vals).reshape(len(gr.radii()), nth, 3)
        np.savez(fn, Q=Q)
        print("source nodes %d in %.0f s" % (len(jobs), time.time() - t0), flush=True)
    c, singles = structure(M)
    print("chi=%g beta=%g N=%d nth=%d monomial %s: c_M=%d, exchanges %s, Omega3=%s m3=%d (arg %.2f deg, ok %s)" % (
        chi, beta, N, nth, lab, c, singles, np.round(W3, 10), m3, np.degrees(np.angle(W3)), TS.check_contour(W3, beta)))
    for fl in (None, TS.ACCURATE_FILL):
        H, det = TS.solve(gr, W3, m3, Q, lmax=m3 + 5, return_details=True, fill=fl)
        print("  fill %-16s parts (%d,%d): %s" % (str(fl if fl else gr.fill), m3, m3, "  ".join(str(np.round(H[i, m3], 9)) for i in range(1 + len(singles)))))
        print("       Z%d%d_%s = %s  Z%d%d_%s = %s  dH_fit %.1e" % (m3, m3, lab, np.round(H[:, m3].sum(), 10), m3 + 1, m3, lab,
              np.round(H[:, m3 + 1].sum(), 10), float(det['dH_fit'].sum())), flush=True)


if __name__ == "__main__":
    main()
