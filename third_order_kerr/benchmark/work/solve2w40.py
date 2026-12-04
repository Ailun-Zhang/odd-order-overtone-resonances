'benchmark version of mixed solve2w.py for off-cut m=0 products (00c1: n0 x conj(n1), W = w0 - conj(w_n3)): 2D LS of all ten\nlinearized Einstein equations (h.n=0 gauge, mixed metric2d) plus Weyl rows rho^-4 psi4[h] and rhob^-4 psi4bar[h] pinned to\nthe PHYSICAL 1D solutions on the same contour (m0_1d.py pinned run: keys f_* psi4, fb_* psi4bar in the S_l(pi-theta)\nbasis; one label).  Fixes vs mixed solve2w: nmode = n3 (mixed built n0 x conj(n0) sources), psi4bar targets without a mirror\ncontour (m=0: conj-world operator = normal one with theta -> pi - theta).'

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
import jets as J
import modes as M
import radial_m0 as RM
import metric2d as MD

PAIRS = [("B+", "U-"), ("U+", "B-"), ("U+", "U-"), ("B+", "B-")]


def targets(chi, w1d, tcol, thcol, W, key, label, reflect):
    """rho^-4 psi4 (key 'f') or rhob^-4 psi4bar (key 'fb', reflect=True) at the 2D collocation nodes: [pair, Mt, Mth]."""
    x, wb = w1d["x"], w1d["wb"]
    lmax = int(w1d["lmax"])
    beta = float(w1d["beta"])
    pa = RM.Path(chi, beta, 4)
    Rv = (1 / pa.rp) * (1 - tcol) * np.exp(1j * np.radians(beta) * tcol)
    class _P: pass
    aux = _P(); aux.chi, aux.rp, aux.rm, aux.r = chi, pa.rp, pa.rm, 1 / Rv
    aux.u = (1 - pa.rp * Rv) / (1 - pa.rm * Rv)
    Phi, lnfac = RM.Path.Phi_and_lnP(aux, W, -2, 0)
    xs = 2 * tcol - 1
    B = np.array([(wb / (x0 - x)) / np.sum(wb / (x0 - x)) for x0 in xs])
    th = (np.pi - thcol) if reflect else thcol
    out = np.zeros((4, len(tcol), len(thcol)), complex)
    for l in range(2, lmax + 1):
        A, ls, b = M.spheroidal(-2, l, 0, chi * W)
        Sl = np.array([M.spheroidal_jet(-2, 0, ls, b, J.Jet.var(t_, 1, 1)).val for t_ in th])
        for ip in range(4):
            f = B @ w1d["%s_%d_%g_%d" % (key, ip, label, l)]
            out[ip] += np.outer(f * np.exp(-lnfac), Sl)
    return out


def main():
    chi, n3, bt, Nt, Nth = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    tagT = sys.argv[6]
    label = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
    md0, md3 = MD.get_mode(chi, 0), MD.get_mode(chi, n3)
    W = md0.w - np.conj(md3.w)
    Mt, Mth = int(float(os.environ.get("BENCHMARK_MTFAC", "1.4")) * Nt), Nth + 3
    t0 = time.time()
    bs, A, Bm, info = MD.build(chi, bt, W, 0, PAIRS, Nt, Nth, Mt, Mth, q=(-1,) * 10, cset="n6", weyl=True, nmode=n3,
                               ucut=float(os.environ.get("MIXED_UCUT2", "0.08")))
    tcol, thcol = info["tcol"], info["thcol"]
    w1 = np.load(MD.DATA / ("w1d_%s.npz" % tagT))
    assert abs(float(w1["beta"]) - bt) < 1e-9, "1D targets must live on the same contour"
    T4 = targets(chi, w1, tcol, thcol, W, "f", label, False)
    T4b = targets(chi, w1, tcol, thcol, W, "fb", label, True)
    Afull = np.vstack([A, info["A4"], info["A4b"]])
    nE, ncolA = A.shape
    del A
    cols = [np.concatenate([Bm[:, ip], T4[ip].reshape(-1), T4b[ip].reshape(-1)]) for ip in range(4)]
    Bfull = np.array(cols).T
    del info["A4"], info["A4b"]
    from threadpoolctl import threadpool_limits
    if os.environ.get("BENCHMARK_SVD", "0") == "1":
        # row/column-scaled economy SVD saved for offline truncation tests (near-null directions of the LS)
        rs0 = np.linalg.norm(Afull, axis=1); rs0[rs0 == 0] = 1
        As = Afull / rs0[:, None]
        cs0 = np.linalg.norm(As, axis=0); cs0[cs0 == 0] = 1
        As /= cs0[None, :]
        with threadpool_limits(limits=int(os.environ.get("BENCHMARK_LS_THREADS", "1"))):
            Us, Ss, Vh = np.linalg.svd(As, full_matrices=False)
        UhB = Us.conj().T @ (Bfull / rs0[:, None])
        bnorm = np.linalg.norm(Bfull / rs0[:, None], axis=0)
        tagS = "n6w_m0_n%d_chi%.4f_b%d_N%d_%d_phys%s" % (n3, chi, int(bt), Nt, Nth, os.environ.get("BENCHMARK_TAG2", ""))
        np.savez(MD.DATA / ("svd_%s.npz" % tagS), S=Ss, Vh=Vh, UhB=UhB, cs=cs0, bnorm=bnorm)
        del Us, As
        print("SVD saved: sigma max %.3e min %.3e" % (Ss[0], Ss[-1]), flush=True)
    with threadpool_limits(limits=int(os.environ.get("BENCHMARK_LS_THREADS", "1"))):
        X, res, rank = MD.solve(Afull, Bfull, inplace=True)
    print("LS res", np.array2string(res, precision=2), "rank %d/%d, %.0fs" % (rank, ncolA, time.time() - t0), flush=True)
    rs = np.linalg.norm(Afull, axis=1); rs[rs == 0] = 1
    parts = {"Einstein": slice(0, nE), "psi4": slice(nE, nE + Mt * Mth), "psi4bar": slice(nE + Mt * Mth, None)}
    for nm, sl in parts.items():
        Ap, Bp, rp_ = Afull[sl], Bfull[sl], rs[sl]
        r_ = np.linalg.norm((Ap @ X - Bp) / rp_[:, None], axis=0) / np.maximum(np.linalg.norm(Bp / rp_[:, None], axis=0), 1e-300)
        print("  %s-row residual per pair %s" % (nm, np.array2string(r_, precision=2)))
    tag = "n6w_m0_n%d_chi%.4f_b%d_N%d_%d_phys%s" % (n3, chi, int(bt), Nt, Nth, os.environ.get("BENCHMARK_TAG2", ""))
    np.save(MD.DATA / ("X_%s.npy" % tag), X)
    meta = dict(chi=chi, sector="m0", n3=n3, beta=bt, W=[W.real, W.imag], m=0, Nt=Nt, Nth=Nth, q=[-1] * bs.nc,
                spin=bs.spin, ph=bs.ph, cset="n6", pairs=PAIRS, lip="phys", lsres=[float(v) for v in res],
                rank=int(rank), ncol=ncolA, w1d=tagT, ucut2=float(os.environ.get("MIXED_UCUT2", "0.08")))
    json.dump(meta, open(MD.DATA / ("X_%s.json" % tag), "w"), indent=1)
    print("saved", tag, "%.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
