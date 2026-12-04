'Third-order channel driver: cubic source of the I0 I0 conj(I_n3) helicity channels on a third_solver grid, solve, z.'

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

CHANNELS = [("U+", "U+", "U-"), ("U+", "U+", "B-"), ("U+", "B+", "U-"), ("U+", "B+", "B-"), ("B+", "B+", "U-"), ("B+", "B+", "B-")]
MULT = [1, 1, 2, 2, 1, 1]
_CACHE = {}
DATADIR = [MD.DATA]


def load2(tag):
    key = (str(DATADIR[0]), tag)
    if key in _CACHE:
        return _CACHE[key]
    meta = json.load(open(DATADIR[0] / ("X_%s.json" % tag)))
    X = np.load(DATADIR[0] / ("X_%s.npy" % tag))
    bs = B2.Basis(meta["chi"], meta["beta"], complex(*meta["W"]), meta["m"], meta["Nt"], meta["Nth"], tuple(meta["q"]),
                  spin=meta["spin"], ph=meta["ph"])
    bs.cset = meta.get("cset", "n6")
    _CACHE[key] = (bs, X, meta)
    return _CACHE[key]


def node(args):
    """Q = Sigma 2 rho^-4 T4[S3/8pi] (height removed) for the six channels at one node."""
    chi, n3, r0, th0, tag0, tag4, datadir = args
    DATADIR[0] = Path(datadir)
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


def run(chi, n3, beta, N, nth, tag0, tag4, datadir=None, workers=None, lmax=6, verbose=True, kappas=()):
    datadir = Path(datadir) if datadir else MD.DATA
    workers = workers or int(os.environ.get("CUBIC_WORKERS", "3"))
    gr = TS.Grid(chi, beta, N, nth)
    md0, md3 = MD.get_mode(chi, 0), MD.get_mode(chi, n3)
    W3 = 2 * md0.w - np.conj(md3.w)
    if not TS.check_contour(W3, beta):
        print("WARNING: beta=%g is not below arg(Omega3)=%.2f deg (outgoing condition ill-posed)" % (beta, np.degrees(np.angle(W3))))
    fn = MD.DATA / ("Q_ch_chi%.4f_n%d_b%d_N%d_th%d_%s_%s.npz" % (chi, n3, int(beta), N, nth, tag0, tag4))
    if fn.exists():
        Q = np.load(fn)["Q"]
    else:
        t0 = time.time()
        jobs = [(chi, n3, r0, t_, tag0, tag4, str(datadir)) for r0 in gr.radii() for t_ in gr.th]
        with ProcessPoolExecutor(workers) as ex:
            vals = list(ex.map(node, jobs, chunksize=1))
        Q = np.array(vals).reshape(len(gr.radii()), nth, len(CHANNELS))
        np.savez(fn, Q=Q, radii=gr.radii(), th=gr.th)
        if verbose:
            print("source nodes: %d in %.0f s -> %s" % (len(jobs), time.time() - t0, fn.name), flush=True)
    H, det = TS.solve(gr, W3, 2, Q, lmax=lmax, return_details=True, kappas=kappas)
    z = sum(MULT[i] * H[i, 2] for i in range(len(CHANNELS)))
    z3 = sum(MULT[i] * H[i, 3] for i in range(len(CHANNELS)))
    z4 = sum(MULT[i] * H[i, 4] for i in range(len(CHANNELS)))
    if verbose:
        print("chi=%g n3=%d beta=%g N=%d nth=%d Omega3=%s kappas=%s  m0=%s m4=%s" % (chi, n3, beta, N, nth, np.round(W3, 8),
              np.round(np.array(kappas), 8), tag0, tag4))
        for i, ch in enumerate(CHANNELS):
            print("  %s x%d  H22 %s  H32 %s  dH_fit %.1e  |g|scri(l=2) %s" % ("".join(c[0] for c in ch), MULT[i],
                  np.round(H[i, 2], 10), np.round(H[i, 3], 10), det['dH_fit'][i], np.array2string(det['gscri'][2][:, i], precision=2)))
        print("  z22 = %s   z32 = %s   z42 = %s" % (np.round(z, 10), np.round(z3, 10), np.round(z4, 10)))
    return dict(z=z, z32=z3, z42=z4, H=H, det=det, W3=W3)


if __name__ == "__main__":
    a = sys.argv
    chi, n3 = float(a[1]), int(a[2])
    res = run(chi, n3, float(a[3]), int(a[4]), int(a[5]), a[6], a[7], a[8] if len(a) > 8 and a[8] != "-" else None)
    if len(a) > 9 and a[9] == "kappa":
        md0, md3 = MD.get_mode(chi, 0), MD.get_mode(chi, n3)
        run(chi, n3, float(a[3]), int(a[4]), int(a[5]), a[6], a[7], a[8] if a[8] != "-" else None,
            kappas=(md0.w - np.conj(md3.w),))
