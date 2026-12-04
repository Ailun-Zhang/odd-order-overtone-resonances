"""Same-sign cubic coupling of a general QNM monomial A_n1 A_n2 A_n3 (overtones of (2,2)) -> spherical (6,6), (7,6)
at Omega3 = w_n1 + w_n2 + w_n3, m = 6 (KY normalization, ordinary powers, all multinomial factors included).
h1 = sum_n A_n E_n;  h2 = sum_{a<=b} A_a A_b h2_ab, h2_aa = h~_aa (UU + 2UB + BB), h2_ab = 2 h~_ab (a != b, plain sum of pairs);
S3(M) = -c_M G'''[E_n1, E_n2, E_n3] - 2 sum_{distinct single index a of M} G''[E_a, h2_rest],  c_M = # distinct orderings.
Pair fields: (0,0) from second_order (tag00 in SECOND_ORDER_DIR dir), (0,1) the m4_01 field, others the m4p fields (m4_pairs.py), all on beta=-50."""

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
import parents as PA
import third_solver as TS
import metric2d as MD
import tensor_vertex as T3
import run66 as R66

SECOND_ORDER_DIR = str((_RELEASE_ROOT / 'third_order_kerr/second_order') / "data")


def pair_tag(chi, a, b, tag00, N2, Nth2):
    a, b = min(a, b), max(a, b)
    if (a, b) == (0, 0):
        return tag00, SECOND_ORDER_DIR
    if (a, b) == (0, 1) and os.path.exists(MD.DATA / ("X_m4_01_chi%.4f_b-50_N%d_%d.json" % (chi, N2, Nth2))):
        return "m4_01_chi%.4f_b-50_N%d_%d" % (chi, N2, Nth2), str(MD.DATA)
    return "m4p_chi%.4f_b-50_N%d_%d_n%d%d" % (chi, N2, Nth2, a, b), str(MD.DATA)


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
        if a == b:
            cfac = 1.0 if (p[0] == q[0]) else 2.0          # UU + 2 UB + BB (labels 'U+','B+' or 'U0','B0' ...)
        else:
            cfac = 2.0                                     # h2_ab = 2 * sum of the four pairs
        h = [[x * cfac for x in row] for row in hj] if h is None else [[h[i][j] + hj[i][j] * cfac for j in range(4)] for i in range(4)]
    return (h, bs.W, bs.m)


def node(args):
    chi, r0, th0, M, tag00, N2, Nth2 = args
    import jet_acceleration  # noqa: F401
    N = 6
    K = KN.Kerr(chi, r0, th0, N, height=True)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=True)
    E = {}
    for n in sorted(set(M)):
        md = MD.get_mode(chi, n)
        p = PA.four(md, K, Kc)
        E[n] = ([[p["U+"][0][i][j] + p["B+"][0][i][j] for j in range(4)] for i in range(4)], md.w, 2)
    c, singles = structure(M)
    W3 = sum(E[n][1] for n in M)
    parts = [(T3.einstein3(K, E[M[0]], E[M[1]], E[M[2]], n=2), -float(c))]
    for a, (b, d) in singles:
        parts.append((T3.einstein2(K, E[a], h2_field(chi, b, d, r0, th0, N, tag00, N2, Nth2), n=2), -2.0))
    out = []
    for T, cc in parts:
        T = [[x * (cc / (8 * np.pi)) for x in row] for row in T]
        out.append((K.Sig * 2 * (K.rho ** -4) * TK.T4_np(K, T, W3, 6)).val)
    while len(out) < 3:
        out.append(0j)
    return out


def main():
    chi, beta, N, nth = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    M = tuple(sorted(int(x) for x in sys.argv[5:8]))
    tag00 = sys.argv[8]
    N2 = int(sys.argv[9]) if len(sys.argv) > 9 else 28
    Nth2 = int(sys.argv[10]) if len(sys.argv) > 10 else 20
    workers = int(os.environ.get("CUBIC_WORKERS", "3"))
    W3 = sum(MD.get_mode(chi, n).w for n in M)
    gr = TS.Grid(chi, beta, N, nth)
    lab = "".join(str(n) for n in M)
    fn = MD.DATA / ("Qprod_%s_chi%.4f_b%d_N%d_th%d_N2%d_%d.npz" % (lab, chi, int(beta), N, nth, N2, Nth2))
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
    print("chi=%g beta=%g N=%d nth=%d monomial A%s: c_M=%d, exchanges %s, Omega3=%s (arg %.2f deg, ok %s)" % (
        chi, beta, N, nth, "A".join(str(n) for n in M), c, singles, np.round(W3, 10), np.degrees(np.angle(W3)), TS.check_contour(W3, beta)))
    for fl in (None, TS.ACCURATE_FILL):
        H, det = TS.solve(gr, W3, 6, Q, lmax=11, return_details=True, fill=fl)
        print("  fill %-16s parts (6,6): %s" % (str(fl if fl else gr.fill), "  ".join(str(np.round(H[i, 6], 9)) for i in range(1 + len(singles)))))
        print("       Z66_%s = %s  Z76_%s = %s  dH_fit %.1e" % (lab, np.round(H[:, 6].sum(), 10), lab, np.round(H[:, 7].sum(), 10),
              float(det['dH_fit'].sum())))


if __name__ == "__main__":
    main()
