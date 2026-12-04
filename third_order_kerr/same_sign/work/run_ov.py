"""Same-sign overtone product (2,2,0)^2 (2,2,1) -> spherical (6,6), (7,6) strains at Omega3 = 2 w0 + w1, m = 6
(KY normalization: coefficient of A0^2 A1, unit spherical (2,2) parents, ordinary powers).
h1 = A0 E0 + A1 E1 (E_n = U+ + B+ of overtone n);  h2 = A0^2 h00 + A0 A1 (2 h01) + ...,  G'[h00] = -G''[E0,E0],
h01 = sum_{x in E0, y in E1} h~(x,y) (G'[h~] = -G''[x,y]);  A0^2 A1 coefficient of the cubic source:
    S3 = -2 G''[E1, h00] - 4 G''[E0, h01] - 3 G'''[E0, E0, E1].
Usage: python -B run_ov.py chi beta N nth tag_h00 tag_h01"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import os
import time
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


H00_DIR = [MD.DATA]


def field_sum(tag, r0, th0, N, mults, datadir=None):
    bs, X, meta = R66.load2(tag, datadir or MD.DATA)
    h = None
    for ip, (p, q) in enumerate(meta["pairs"]):
        Kh, hj = MD.field_jets(bs, X[:, ip], r0, th0, N)
        c = mults(p, q)
        h = [[x * c for x in row] for row in hj] if h is None else [[h[a][b] + hj[a][b] * c for b in range(4)] for a in range(4)]
    return (h, bs.W, bs.m)


def node(args):
    chi, r0, th0, tag00, tag01 = args[:5]
    dir00 = args[5] if len(args) > 5 else None
    import jet_acceleration  # noqa: F401
    N = 6
    md0, md1 = MD.get_mode(chi, 0), MD.get_mode(chi, 1)
    K = KN.Kerr(chi, r0, th0, N, height=True)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=True)
    p0, p1 = PA.four(md0, K, Kc), PA.four(md1, K, Kc)
    E0 = ([[p0["U+"][0][a][b] + p0["B+"][0][a][b] for b in range(4)] for a in range(4)], md0.w, 2)
    E1 = ([[p1["U+"][0][a][b] + p1["B+"][0][a][b] for b in range(4)] for a in range(4)], md1.w, 2)
    h00 = field_sum(tag00, r0, th0, N, lambda p, q: 1.0 if p == q else 2.0, dir00)
    h01 = field_sum(tag01, r0, th0, N, lambda p, q: 1.0)
    W3, m3 = 2 * md0.w + md1.w, 6
    parts = [(T3.einstein3(K, E0, E0, E1, n=2), -3.0), (T3.einstein2(K, E1, h00, n=2), -2.0), (T3.einstein2(K, E0, h01, n=2), -4.0)]
    out = []
    for T, c in parts:
        T = [[x * (c / (8 * np.pi)) for x in row] for row in T]
        out.append((K.Sig * 2 * (K.rho ** -4) * TK.T4_np(K, T, W3, m3)).val)
    return out


def main():
    chi, beta, N, nth, tag00, tag01 = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
    dir00 = sys.argv[7] if len(sys.argv) > 7 else None
    workers = int(os.environ.get("CUBIC_WORKERS", "3"))
    md0, md1 = MD.get_mode(chi, 0), MD.get_mode(chi, 1)
    W3, m3 = 2 * md0.w + md1.w, 6
    gr = TS.Grid(chi, beta, N, nth)
    fn = MD.DATA / ("Qov_chi%.4f_b%d_N%d_th%d_%s.npz" % (chi, int(beta), N, nth, tag01))
    if fn.exists():
        Q = np.load(fn)["Q"]
    else:
        t0 = time.time()
        jobs = [(chi, r0, t_, tag00, tag01, dir00) for r0 in gr.radii() for t_ in gr.th]
        with ProcessPoolExecutor(workers) as ex:
            vals = list(ex.map(node, jobs, chunksize=2))
        Q = np.array(vals).reshape(len(gr.radii()), nth, 3)
        np.savez(fn, Q=Q)
        print("source nodes %d in %.0f s" % (len(jobs), time.time() - t0), flush=True)
    print("chi=%g beta=%g N=%d nth=%d Omega3 = 2w0+w1 = %s (arg %.2f deg, ok %s)" % (chi, beta, N, nth, np.round(W3, 10),
          np.degrees(np.angle(W3)), TS.check_contour(W3, beta)))
    for fl in (None, TS.ACCURATE_FILL):
        H, det = TS.solve(gr, W3, m3, Q, lmax=11, return_details=True, fill=fl)
        z66, z76 = H[:, 6].sum(), H[:, 7].sum()
        print("  fill %-16s parts (6,6): -3G''' %s  -2G''[E1,h00] %s  -4G''[E0,h01] %s" % (str(fl if fl else gr.fill),
              np.round(H[0, 6], 9), np.round(H[1, 6], 9), np.round(H[2, 6], 9)))
        print("       Z66_001 = %s  Z76_001 = %s  dH_fit %.1e" % (np.round(z66, 10), np.round(z76, 10), det['dH_fit'].sum()))


if __name__ == "__main__":
    main()
