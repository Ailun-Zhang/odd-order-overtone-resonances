"Second-order (4,4) couplings by the 1D psi4 route (no 2D field): spherical (L,4) strain of the coefficient of\nA0^2, A0 A1, A1^2 in h2 (unit spherical (2,2) parents, ordinary powers):\n   00: G'[h] = -G''[E0,E0] at 2 w0;   01: G'[h] = -2 G''[E0,E1] at w0 + w1;   11: G'[h] = -G''[E1,E1] at 2 w1.\nSource Q = Sigma 2 rho^-4 T4[S/8pi] (height removed), third_solver grid on beta, m = 4.\nChecks at chi=0: 00 = 0.153122626963-0.010443911002i (radial), 01 = 0.29176498-0.03590304i (one_overtone), 11 = 0.160205946498\n-0.016336675089i (two_overtones).\nOptional 5th argument: comma-separated pair keys (e.g. 02 for the coefficient of A0 A2, factor 2 included)."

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
import teuk as TK
import kerr_np as KN
import parents as PA
import third_solver as TS
import metric2d as MD
import tensor_vertex as T3

REF0 = {"00": 0.153122626963 - 0.010443911002j, "01": 0.29176498 - 0.03590304j, "11": 0.160205946498 - 0.016336675089j}
PAIRS = [("00", 1.0), ("01", 2.0), ("11", 1.0)]


def node(args):
    chi, r0, th0 = args[:3]
    pairs = args[3] if len(args) > 3 else PAIRS
    import jet_acceleration  # noqa: F401
    N = 6
    K = KN.Kerr(chi, r0, th0, N, height=True)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=True)
    E = {}
    for n in sorted(set(ch for key, c in pairs for ch in key)):
        md = MD.get_mode(chi, int(n))
        p = PA.four(md, K, Kc)
        E[n] = ([[p["U+"][0][a][b] + p["B+"][0][a][b] for b in range(4)] for a in range(4)], md.w, 2)
    out = []
    for key, c in pairs:
        x, y = E[key[0]], E[key[1]]
        G2 = T3.einstein2(K, x, y, n=2)
        T = [[v * (-c / (8 * np.pi)) for v in row] for row in G2]
        out.append((K.Sig * 2 * (K.rho ** -4) * TK.T4_np(K, T, x[1] + y[1], 4)).val)
    return out


def main():
    chi = float(sys.argv[1])
    beta = float(sys.argv[2]) if len(sys.argv) > 2 else -50.0
    N = int(sys.argv[3]) if len(sys.argv) > 3 else 36
    nth = int(sys.argv[4]) if len(sys.argv) > 4 else 16
    workers = int(os.environ.get("CUBIC_WORKERS", "3"))
    pairs = PAIRS if len(sys.argv) <= 5 else [(k, 1.0 if k[0] == k[1] else 2.0) for k in sys.argv[5].split(",")]
    Ws = {key: MD.get_mode(chi, int(key[0])).w + MD.get_mode(chi, int(key[1])).w for key, c in pairs}
    gr = TS.Grid(chi, beta, N, nth)
    suf = "" if pairs == PAIRS else "_" + "_".join(k for k, c in pairs)
    fn = MD.DATA / ("Q44_chi%.4f_b%d_N%d_th%d%s.npz" % (chi, int(beta), N, nth, suf))
    if fn.exists():
        Q = np.load(fn)["Q"]
    else:
        t0 = time.time()
        jobs = [(chi, r0, t_, pairs) for r0 in gr.radii() for t_ in gr.th]
        with ProcessPoolExecutor(workers) as ex:
            vals = list(ex.map(node, jobs, chunksize=2))
        Q = np.array(vals).reshape(len(gr.radii()), nth, len(pairs))
        np.savez(fn, Q=Q)
        print("source nodes %d in %.0f s" % (len(jobs), time.time() - t0), flush=True)
    print("chi=%g beta=%g N=%d nth=%d" % (chi, beta, N, nth))
    for ic, (key, c) in enumerate(pairs):
        W = Ws[key]
        res = []
        for fl in (None, TS.ACCURATE_FILL):
            H, det = TS.solve(gr, W, 4, Q[:, :, ic], lmax=10, return_details=True, fill=fl)
            res.append((H, det))
        H, det = res[1]
        Hs = res[0][0]
        line = "  R44_%s = %s  (other fill %s, |d| %.1e, dH_fit %.1e)  R54_%s = %s  R64_%s = %s  W=%s ok=%s" % (
            key, np.round(H[4], 10), np.round(Hs[4], 10), abs(H[4] - Hs[4]), float(np.max(det['dH_fit'])), key, np.round(H[5], 10), key,
            np.round(H[6], 10), np.round(W, 8), TS.check_contour(W, beta))
        if chi == 0 and key in REF0:
            line += "  [ref %s |d| %.1e]" % (REF0[key], abs(H[4] - REF0[key]))
        print(line, flush=True)


if __name__ == "__main__":
    main()
