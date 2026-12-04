"""P5 step 1: chi=0 second-order m=0 fields of the 0 x conj(1) helicity pairs at Omega2 = w0 - conj(w1) (off the cut),
h.n=0 gauge, mixed 2D least-squares solver, contour beta=-88 (beta < arg Omega2 = -85.75 deg).
Check: psi4 (L,0) strains of 2*sum(pairs) vs one_overtone 0c1 quadratic strains (RWZ, per unit parent product):
  H20 = 0.01760223+0.08292667i, H30 = 0.00690640+0.00362562i, H40 = -0.00016373-0.00171991i."""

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
import modes as M
import teuk as TK
import metric2d as MD

PAIRS = [("B+", "U-"), ("U+", "B-"), ("U+", "U-"), ("B+", "B-")]
R22 = {2: 0.01760223 + 0.08292667j, 3: 0.00690640 + 0.00362562j, 4: -0.00016373 - 0.00171991j}


def _psi4(args):
    tag, ip, r0, th0 = args
    meta = json.load(open(MD.DATA / ("X_%s.json" % tag)))
    X = np.load(MD.DATA / ("X_%s.npy" % tag))
    import basis2d as B2
    bs = B2.Basis(meta["chi"], meta["beta"], complex(*meta["W"]), meta["m"], meta["Nt"], meta["Nth"], tuple(meta["q"]),
                  spin=meta["spin"], ph=meta["ph"])
    bs.cset = meta["cset"]
    K, h = MD.field_jets(bs, X[:, ip], r0, th0, 2)
    return TK.psi4_jet(K, h, bs.W, bs.m).val


def strains(tag, npairs, chi, beta, W, m, nth=16, lmax=4, workers=4):
    x, wq = np.polynomial.legendre.leggauss(nth)
    th = np.arccos(x)
    rp = 1 + np.sqrt(1 - chi * chi)
    ts = [1 - 4e-4, 1 - 2e-4, 1 - 1e-4]
    rs = [1 / ((1 / rp) * (1 - t) * np.exp(1j * np.radians(beta) * t)) for t in ts]
    jobs = [(tag, ip, r0, t0) for ip in range(npairs) for r0 in rs for t0 in th]
    with ProcessPoolExecutor(workers) as ex:
        v = np.array(list(ex.map(_psi4, jobs, chunksize=4))).reshape(npairs, len(ts), nth)
    out = np.zeros((npairs, lmax + 1), complex)
    A = np.array([[1, 1 / r0, 1 / r0 ** 2] for r0 in rs])
    for ip in range(npairs):
        V = v[ip] * np.array(rs)[:, None]
        c = np.linalg.solve(A, V)
        Hth = (2 / W ** 2) * 2 ** (2j * W) * c[0]
        for L in range(max(2, abs(m)), lmax + 1):
            out[ip, L] = 2 * np.pi * np.sum(wq * Hth * M.swsh_vals(-2, L, m, th))
    return out


def main():
    Nt, Nth = int(sys.argv[1]), int(sys.argv[2])
    beta = float(sys.argv[3]) if len(sys.argv) > 3 else -88.0
    chi = 0.0
    workers = int(os.environ.get("CUBIC_WORKERS", "4"))
    md0, md1 = MD.get_mode(chi, 0), MD.get_mode(chi, 1)
    W = md0.w - np.conj(md1.w)
    print("Omega2 = %s arg %.3f deg, beta %g" % (W, np.degrees(np.angle(W)), beta), flush=True)
    t0 = time.time()
    bs, A, Bm, info = MD.build(chi, beta, W, 0, PAIRS, Nt, Nth, int(1.4 * Nt), Nth + 3, nmode=1, q=(-1,) * 6,
                               cset="n6", workers=workers)
    X, res, rank = MD.solve(A, Bm)
    tag = "p5_m0_n1_chi%.4f_b%d_N%d_%d" % (chi, int(beta), Nt, Nth)
    np.save(MD.DATA / ("X_%s.npy" % tag), X)
    meta = dict(chi=chi, sector="m0", n3=1, beta=beta, W=[W.real, W.imag], m=0, Nt=Nt, Nth=Nth, q=[-1] * 6,
                spin=bs.spin, ph=bs.ph, cset="n6", pairs=PAIRS, lsres=[float(x) for x in res], rank=int(rank),
                ncol=int(A.shape[1]))
    json.dump(meta, open(MD.DATA / ("X_%s.json" % tag), "w"), indent=1)
    print("LS residual per pair %s, rank %d/%d, %.0f s; saved %s" % (np.array2string(res, precision=2), rank, A.shape[1],
          time.time() - t0, tag), flush=True)
    H = strains(tag, len(PAIRS), chi, beta, W, 0, workers=workers)
    tot = 2 * H.sum(axis=0)
    for ip, (p, q) in enumerate(PAIRS):
        print("  pair %s%s (unit norm): H20 %s H30 %s H40 %s" % (p, q, np.round(H[ip, 2], 9), np.round(H[ip, 3], 9), np.round(H[ip, 4], 9)))
    for L in (2, 3, 4):
        print("  2*sum H_%d0 = %s   one_overtone %s   |diff| %.1e" % (L, np.round(tot[L], 9), R22[L], abs(tot[L] - R22[L])))


if __name__ == "__main__":
    main()
