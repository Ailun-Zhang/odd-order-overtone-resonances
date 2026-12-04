"""m=0 second-order metrics for BOTH lips on a target contour (e.g. beta_R=-50), by the 2D LS with Weyl constraints:
rho^-4 psi4[h] and rhob^-4 psi4bar[h] fixed to the 1D lip solutions (weyl1d.py on beta_t and on the mirror -beta_t).
psi4bar[h_xy](r) = conj( psi4[h_{conj pair}](conj r) ) with the lip swapped.  Pairs: (U+,B+ of n=0) x (U-,B- of n3).
Usage: python -B solve2w.py chi n3 beta_t Nt Nth w1d_tag_target w1d_tag_mirror [wweyl]"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import json
import time
import numpy as np
import jets as J
import modes as M
import radial_m0 as RM
import metric2d as MD

PAIRS = [("B+", "U-"), ("U+", "B-"), ("U+", "U-"), ("B+", "B-")]
CONJ = {0: 0, 1: 1, 2: 3, 3: 2}


def targets(chi, w1d, tcol, thcol, W, conj_mode=False):
    """rho^-4 psi4 (height removed) at nodes for every (pair, lip): array [pair, lip, Mt, Mth]."""
    x, wb = w1d["x"], w1d["wb"]
    lips = list(w1d["lips"])
    lmax = int(w1d["lmax"])
    beta = float(w1d["beta"])
    pa = RM.Path(chi, beta, 4)
    rp, rm = pa.rp, pa.rm
    Rv = (1 / rp) * (1 - tcol) * np.exp(1j * np.radians(beta) * tcol)
    class _P: pass
    aux = _P(); aux.chi, aux.rp, aux.rm, aux.r = chi, rp, rm, 1 / Rv
    aux.u = (1 - rp * Rv) / (1 - rm * Rv)
    Phi, lnfac = RM.Path.Phi_and_lnP(aux, W, -2, 0)
    xs = 2 * tcol - 1
    B = np.array([(wb / (x0 - x)) / np.sum(wb / (x0 - x)) for x0 in xs])        # barycentric rows
    out = np.zeros((4, len(lips), len(tcol), len(thcol)), complex)
    for l in range(2, lmax + 1):
        A, ls, b = M.spheroidal(-2, l, 0, chi * W)
        Sl = np.array([M.spheroidal_jet(-2, 0, ls, b, J.Jet.var(t_, 1, 1)).val for t_ in thcol])
        for ip in range(4):
            for iL, L in enumerate(lips):
                f = B @ w1d["f_%d_%g_%d" % (ip, L, l)]
                out[ip, iL] += np.outer(f * np.exp(-lnfac), Sl)
    return out, lips


def main():
    chi, n3, bt, Nt, Nth = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    if Nt * Nth >= int(__import__("os").environ.get("MIXED_LM_MIN", "1700")) or __import__("os").environ.get("MIXED_LSDRIVER", "gelsy") != "gelsy":
        import solve2w_lm   # same LS problem, low-memory assembly/solve (validated in t_lm.py: matrix identical, X to 4e-13)
        return solve2w_lm.main()
    tagT, tagM = sys.argv[6], sys.argv[7]
    ww = float(sys.argv[8]) if len(sys.argv) > 8 else 1.0
    # n3 != 0: the mirror file must hold the (n3, 0) pairs (weyl1d na,nb = n3,0) solved with lips -L
    md0, md3 = MD.get_mode(chi, 0), MD.get_mode(chi, n3)
    W = md0.w - np.conj(md3.w)
    Mt, Mth = int(1.4 * Nt), Nth + 3
    t0 = time.time()
    bs, A, Bm, info = MD.build(chi, bt, W, 0, PAIRS, Nt, Nth, Mt, Mth, q=(-1,) * 10, cset="n6", weyl=True, ucut=float(__import__("os").environ.get("MIXED_UCUT2", "0.08")))
    tcol, thcol = info["tcol"], info["thcol"]
    wT = np.load(MD.DATA / ("w1d_%s.npz" % tagT))
    wM = np.load(MD.DATA / ("w1d_%s.npz" % tagM))
    T4, lips = targets(chi, wT, tcol, thcol, W)
    T4m, lipsm = targets(chi, wM, tcol, thcol, -np.conj(W))
    Afull = np.vstack([A, ww * info["A4"], ww * info["A4b"]])
    nE, ncolA = A.shape
    del A
    cols, names = [], []
    for ip in range(4):
        for iL, L in enumerate(lips):
            iLm = lipsm.index(-L)
            t4 = T4[ip, iL].reshape(-1)
            t4b = np.conj(T4m[CONJ[ip], iLm]).reshape(-1)
            cols.append(np.concatenate([Bm[:, ip], ww * t4, ww * t4b]))
            names.append((ip, L))
    Bfull = np.array(cols).T
    del info["A4"], info["A4b"]
    X, res, rank = MD.solve(Afull, Bfull, inplace=True)
    print("LS res", np.array2string(res, precision=2), "rank %d/%d, %.0fs" % (rank, ncolA, time.time() - t0))
    # residual of Einstein rows alone, per column
    AE = Afull[:nE]
    rs = np.linalg.norm(AE, axis=1); rs[rs == 0] = 1
    eres = np.linalg.norm((AE @ X - Bm[:, [n[0] for n in names]]) / rs[:, None], axis=0) / np.linalg.norm(Bm[:, [n[0] for n in names]] / rs[:, None], axis=0)
    print("Einstein-row residual per column", np.array2string(eres, precision=2))
    for iL, L in enumerate(lips):
        sel = [k for k, n in enumerate(names) if n[1] == L]
        Xl = X[:, sel]
        tag = "n6w_m0_n%d_chi%.4f_b%d_N%d_%d_lip%d%s" % (n3, chi, int(bt), Nt, Nth, int(L), __import__("os").environ.get("MIXED_TAG2", ""))
        np.save(MD.DATA / ("X_%s.npy" % tag), Xl)
        meta = dict(chi=chi, sector="m0", n3=n3, beta=bt, W=[W.real, W.imag], m=0, Nt=Nt, Nth=Nth, q=[-1] * bs.nc,
                    spin=bs.spin, ph=bs.ph, cset="n6", pairs=PAIRS, lip=L, lsres=[float(res[k]) for k in sel],
                    eres=[float(eres[k]) for k in sel], rank=int(rank), ncol=ncolA, w1d=[tagT, tagM])
        json.dump(meta, open(MD.DATA / ("X_%s.json" % tag), "w"), indent=1)
        print("saved", tag)


if __name__ == "__main__":
    main()
