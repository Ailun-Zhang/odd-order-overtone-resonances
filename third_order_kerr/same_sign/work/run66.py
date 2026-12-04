'Same-sign cubic coupling (2,2,0)^3 -> spherical (6,6) and (7,6) strains at Omega3 = 3 w0, m = 6 (KY normalization:\nper unit spherical (2,2) parent strain cubed, ordinary powers).'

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
from pathlib import Path
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import teuk as TK
import kerr_np as KN
import parents as PA
import basis2d as B2
import third_solver as TS
import metric2d as MD
import tensor_vertex as T3

_CACHE = {}
ZREF0 = 0.04034431403 - 0.00653401298j          # Chen-Xie / radial, chi = 0


def load2(tag, datadir):
    key = (str(datadir), tag)
    if key not in _CACHE:
        meta = json.load(open(Path(datadir) / ("X_%s.json" % tag)))
        X = np.load(Path(datadir) / ("X_%s.npy" % tag))
        bs = B2.Basis(meta["chi"], meta["beta"], complex(*meta["W"]), meta["m"], meta["Nt"], meta["Nth"], tuple(meta["q"]),
                      spin=meta["spin"], ph=meta["ph"])
        bs.cset = meta.get("cset", "n6")
        _CACHE[key] = (bs, X, meta)
    return _CACHE[key]


def node(args):
    chi, r0, th0, tag4, datadir, fast = args
    if fast:
        import jet_acceleration  # noqa: F401  (exact-arithmetic caching of swsh/radial jets)
    N = 6
    md0 = MD.get_mode(chi, 0)
    K = KN.Kerr(chi, r0, th0, N, height=True)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=True)
    p0 = PA.four(md0, K, Kc)
    hE = [[p0["U+"][0][a][b] + p0["B+"][0][a][b] for b in range(4)] for a in range(4)]
    E = (hE, md0.w, 2)
    bs, X, meta = load2(tag4, datadir)
    hEE = None
    for ip, (p, q) in enumerate(meta["pairs"]):
        Kh, hj = MD.field_jets(bs, X[:, ip], r0, th0, N)
        mult = 1.0 if p == q else 2.0
        hEE = [[x * mult for x in row] for row in hj] if hEE is None else [[hEE[a][b] + hj[a][b] * mult for b in range(4)] for a in range(4)]
    H2 = (hEE, bs.W, bs.m)
    W3, m3 = 3 * md0.w, 6
    S3 = T3.einstein3(K, E, E, E, n=2)
    S2 = T3.einstein2(K, E, H2, n=2)
    out = []
    for T, c in ((S3, -1.0), (S2, -2.0)):
        T = [[x * (c / (8 * np.pi)) for x in row] for row in T]
        out.append((K.Sig * 2 * (K.rho ** -4) * TK.T4_np(K, T, W3, m3)).val)
    return out


def run(chi, beta, N, nth, tag4, datadir=None, workers=None, fast=True, lmax=11, fills=None):
    datadir = Path(datadir) if datadir else MD.DATA
    workers = workers or int(os.environ.get("CUBIC_WORKERS", "3"))
    md0 = MD.get_mode(chi, 0)
    W3, m3 = 3 * md0.w, 6
    gr = TS.Grid(chi, beta, N, nth)
    fn = MD.DATA / ("Q66_chi%.4f_b%d_N%d_th%d_%s.npz" % (chi, int(beta), N, nth, tag4))
    if fn.exists():
        Q = np.load(fn)["Q"]
    else:
        t0 = time.time()
        jobs = [(chi, r0, t_, tag4, str(datadir), fast) for r0 in gr.radii() for t_ in gr.th]
        with ProcessPoolExecutor(workers) as ex:
            vals = list(ex.map(node, jobs, chunksize=2))
        Q = np.array(vals).reshape(len(gr.radii()), nth, 2)
        np.savez(fn, Q=Q, radii=gr.radii(), th=gr.th)
        print("source nodes %d in %.0f s -> %s" % (len(jobs), time.time() - t0, fn.name), flush=True)
    print("chi=%g beta=%g N=%d nth=%d Omega3=3w0=%s (arg %.2f deg, contour_ok %s), m4 field %s" % (
        chi, beta, N, nth, np.round(W3, 10), np.degrees(np.angle(W3)), TS.check_contour(W3, beta), tag4))
    res = {}
    for fl in (fills or [None, TS.ACCURATE_FILL]):
        H, det = TS.solve(gr, W3, m3, Q, lmax=lmax, return_details=True, fill=fl)
        z66, z76 = H[0, 6] + H[1, 6], H[0, 7] + H[1, 7]
        dz = det['dH_fit'].sum()
        res[str(fl)] = (z66, z76, dz)
        print("  fill %-16s G''' part %s  2G''[E,hEE] part %s" % (str(fl if fl else gr.fill), np.round(H[0, 6], 10), np.round(H[1, 6], 10)))
        print("       Z66 = %s  Z76 = %s  dH_fit %.1e  |g|scri %s" % (np.round(z66, 10), np.round(z76, 10), dz,
              np.array2string(det['gscri'][6][:, 1], precision=2)))
        if chi == 0:
            print("       chi=0 reference %s: |d| %.1e (rel %.1e)" % (ZREF0, abs(z66 - ZREF0), abs(z66 - ZREF0) / abs(ZREF0)))
    H, det = TS.solve(gr, W3, m3, Q, lmax=13, return_details=True, fill=TS.ACCURATE_FILL, variants=[])
    print("  lmax 13 (spheroidal truncation check), fill %s: Z66 = %s  Z76 = %s" % (str(TS.ACCURATE_FILL),
          np.round(H[0, 6] + H[1, 6], 10), np.round(H[0, 7] + H[1, 7], 10)))
    return res


if __name__ == "__main__":
    a = sys.argv
    run(float(a[1]), float(a[2]), int(a[3]), int(a[4]), a[5], a[6] if len(a) > 6 and a[6] != "-" else None)
