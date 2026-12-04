'R2 1d.'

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
import third_solver as TS
import metric2d as MD
import tensor_vertex as T3
import pmodes as PM


def pairs_of(spec):
    """'a x b' pairs; a key may carry a U/B prefix (single-helicity part of the parent, for diagnostics).
    The factor is that of the full parents (1 if the parent keys coincide, else 2), so U/B parts add up to the pair."""
    out = []
    for p in spec.split(","):
        a, b = p.split("x")
        out.append((a, b, 1.0 if a.lstrip("UB") == b.lstrip("UB") else 2.0))
    return out


def field(chi, key, K, Kc):
    if key[0] in "UB":
        U, B = PM.UB(chi, key[1:], K, Kc)
        return U if key[0] == "U" else B
    return PM.E(chi, key, K, Kc)


def node(args):
    chi, r0, th0, pairs = args
    import jet_acceleration  # noqa: F401
    N = 6
    K = KN.Kerr(chi, r0, th0, N, height=True)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=True)
    E = {k: field(chi, k, K, Kc) for k in sorted(set([a for a, b, c in pairs] + [b for a, b, c in pairs]))}
    out = []
    for a, b, c in pairs:
        x, y = E[a], E[b]
        G2 = T3.einstein2(K, x, y, n=2)
        T = [[v * (-c / (8 * np.pi)) for v in row] for row in G2]
        out.append((K.Sig * 2 * (K.rho ** -4) * TK.T4_np(K, T, x[1] + y[1], x[2] + y[2])).val)
    return out


def main():
    chi, beta, N, nth, spec = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    workers = int(os.environ.get("CUBIC_WORKERS", "3"))
    pairs = pairs_of(spec)
    gr = TS.Grid(chi, beta, N, nth)
    fn = MD.DATA / ("Q2_chi%.4f_b%d_N%d_th%d_%s.npz" % (chi, int(beta), N, nth, spec.replace(",", "_")))
    if fn.exists():
        Q = np.load(fn)["Q"]
    else:
        t0 = time.time()
        for k in sorted(set([a.lstrip("UB") for a, b, c in pairs] + [b.lstrip("UB") for a, b, c in pairs])):
            PM.get(chi, k)                       # QNM + normalization cached to data/ before the pool starts
        jobs = [(chi, r0, t_, pairs) for r0 in gr.radii() for t_ in gr.th]
        with ProcessPoolExecutor(workers) as ex:
            vals = list(ex.map(node, jobs, chunksize=2))
        Q = np.array(vals).reshape(len(gr.radii()), nth, len(pairs))
        np.savez(fn, Q=Q)
        print("source nodes %d in %.0f s" % (len(jobs), time.time() - t0), flush=True)
    print("chi=%g beta=%g N=%d nth=%d" % (chi, beta, N, nth))
    for ic, (a, b, c) in enumerate(pairs):
        ma, mb = PM.get(chi, a.lstrip("UB")), PM.get(chi, b.lstrip("UB"))
        W, m = ma.w + mb.w, ma.m + mb.m
        res = [TS.solve(gr, W, m, Q[:, :, ic], lmax=max(10, m + 5), return_details=True, fill=fl) for fl in (None, TS.ACCURATE_FILL)]
        (H, det), Hs = res[1], res[0][0]
        print("  pair %sx%s (c=%g) W=%s m=%d ok=%s  dH_fit %.1e" % (a, b, c, np.round(W, 8), m, TS.check_contour(W, beta), float(np.max(det['dH_fit']))))
        for L in range(m, m + 3):
            print("    R%d%d_%sx%s = %s  (other fill %s, |d| %.1e)" % (L, m, a, b, np.round(H[L], 10), np.round(Hs[L], 10), abs(H[L] - Hs[L])), flush=True)


if __name__ == "__main__":
    main()
