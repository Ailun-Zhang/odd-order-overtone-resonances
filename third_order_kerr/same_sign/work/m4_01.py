"m=4 second-order pair fields with one n=1 leg: h~(x, y), x in {U+, B+} of n=0, y in {U1, B1} = {U+, B+} of n=1,\nG'[h~] = -G''[x, y] (unit normalization), at W = w0 + w1, h.n=0 gauge, 2D least squares (copy of mixed/second_order metric2d.build\nwith a node function that also provides the n=1 positive parents).  The A0 A1 coefficient of h2 is 2 * sum of the four.\nCheck (chi=0): (4,4) psi4 strain of 2*sum vs one_overtone H44^(2)/(A0 A1) = 0.29176498-0.03590304i."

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
import jets as J
import modes as M
import kerr_np as KN
import parents as PA
import second as SE
import opcoef as OC
import basis2d as B2
import teuk as TK
import metric2d as MD

PAIRS = [("U+", "U1"), ("U+", "B1"), ("B+", "U1"), ("B+", "B1")]
H44_R22 = 0.29176498 - 0.03590304j


def node_work01(args):
    chi, r0, th0, W, m, pairs = args
    import jet_acceleration  # noqa: F401
    comps = OC.COMPS
    C = OC.node_coeffs(chi, r0, th0, W, m, comps=comps)
    K = KN.Kerr(chi, r0, th0, 2, height=True)
    tv = MD.tetvals(K)
    CI = np.array([[MD.project(C[d, k], tv) for k in range(len(comps))] for d in range(6)])
    K = KN.Kerr(chi, r0, th0, 4, height=True)
    Kc = KN.Kerr(chi, r0, th0, 4, conj=True, height=True)
    p0 = PA.four(MD.get_mode(chi, 0), K, Kc)
    p1 = PA.four(MD.get_mode(chi, 1), K, Kc)
    par = {"U+": p0["U+"], "B+": p0["B+"], "U1": p1["U+"], "B1": p1["B+"]}
    F = {k: SE.Field(K, *par[k]) for k in par}
    S = [-MD.project(KN.vals(SE.einstein2(K, F[p], F[q])), tv) for p, q in pairs]
    return CI, np.array(S)


def build01(chi, beta, W, m, pairs, Nt, Nth, Mt, Mth, workers, ucut=0.08):
    bs = B2.Basis(chi, beta, W, m, Nt, Nth, (-1,) * 6, spin=B2.SPIN, ph=B2.PH)
    bs.cset = "n6"
    tc = MD.t_cut(bs, ucut)
    j = np.arange(Mt)
    xg = np.cos((2 * j + 1) * np.pi / (2 * Mt))[::-1]
    tcol = tc + (1 - tc) * (xg + 1) / 2
    xl, wl = np.polynomial.legendre.leggauss(Mth)
    thcol = np.arccos(xl)[::-1]
    rcol = bs.r_of_t(tcol)
    jobs = [(chi, r0, th0, W, m, pairs) for r0 in rcol for th0 in thcol]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(node_work01, jobs, chunksize=2))
    tnode = time.time() - t0
    nc = 6
    CI = np.array([x[0] for x in res]).reshape(Mt, Mth, 6, nc, 10)
    S = np.array([x[1] for x in res]).reshape(Mt, Mth, len(pairs), 10)
    fr = np.zeros((nc, Mt, Nt, 3), complex)
    for a, r0 in enumerate(rcol):
        rj = J.Jet.var(r0, 0, 2)
        for k in range(nc):
            fr[k, a] = B2.univariate_coeffs(bs.radial_jets(k, rj), 0)
    gth = np.zeros((nc, Mth, Nth, 3), complex)
    for b_, th0 in enumerate(thcol):
        tj = J.Jet.var(th0, 1, 2)
        for k in range(nc):
            gth[k, b_] = B2.univariate_coeffs(bs.angular_jets(k, tj), 1)
    A = np.zeros((Mt, Mth, 10, nc, Nt, Nth), complex)
    for d, (p, qq) in enumerate(OC.MONO):
        A += np.einsum('abkI,kai,kbj->abIkij', CI[:, :, d], fr[:, :, :, p], gth[:, :, :, qq])
    A = A.reshape(Mt * Mth * 10, nc * Nt * Nth)
    Bm = S.transpose(0, 1, 3, 2).reshape(Mt * Mth * 10, len(pairs))
    return bs, A, Bm, tnode


def _psi4(args):
    tag, ip, r0, th0 = args
    meta = json.load(open(MD.DATA / ("X_%s.json" % tag)))
    X = np.load(MD.DATA / ("X_%s.npy" % tag))
    bs = B2.Basis(meta["chi"], meta["beta"], complex(*meta["W"]), meta["m"], meta["Nt"], meta["Nth"], tuple(meta["q"]),
                  spin=meta["spin"], ph=meta["ph"])
    bs.cset = "n6"
    K, h = MD.field_jets(bs, X[:, ip], r0, th0, 2)
    return TK.psi4_jet(K, h, bs.W, bs.m).val


def strains(tag, npairs, chi, beta, W, m, workers, nth=20, Ls=(4, 5, 6)):
    x, wq = np.polynomial.legendre.leggauss(nth)
    th = np.arccos(x)
    rp = 1 + np.sqrt(1 - chi * chi)
    ts = [1 - 4e-4, 1 - 2e-4, 1 - 1e-4]
    rs = [1 / ((1 / rp) * (1 - t) * np.exp(1j * np.radians(beta) * t)) for t in ts]
    jobs = [(tag, ip, r0, t0) for ip in range(npairs) for r0 in rs for t0 in th]
    with ProcessPoolExecutor(workers) as ex:
        v = np.array(list(ex.map(_psi4, jobs, chunksize=4))).reshape(npairs, len(ts), nth)
    A = np.array([[1, 1 / r0, 1 / r0 ** 2] for r0 in rs])
    out = np.zeros((npairs, max(Ls) + 1), complex)
    for ip in range(npairs):
        c = np.linalg.solve(A, v[ip] * np.array(rs)[:, None])
        Hth = (2 / W ** 2) * 2 ** (2j * W) * c[0]
        for L in Ls:
            out[ip, L] = 2 * np.pi * np.sum(wq * Hth * M.swsh_vals(-2, L, m, th))
    return out


def main():
    chi, beta, Nt, Nth = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    workers = int(os.environ.get("CUBIC_WORKERS", "3"))
    md0, md1 = MD.get_mode(chi, 0), MD.get_mode(chi, 1)
    W, m = md0.w + md1.w, 4
    Mt, Mth = int(1.4 * Nt), Nth + 3
    t0 = time.time()
    bs, A, Bm, tnode = build01(chi, beta, W, m, PAIRS, Nt, Nth, Mt, Mth, workers)
    X, res, rank = MD.solve(A, Bm)
    tag = "m4_01_chi%.4f_b%d_N%d_%d" % (chi, int(beta), Nt, Nth)
    np.save(MD.DATA / ("X_%s.npy" % tag), X)
    meta = dict(chi=chi, sector="m4", n3=0, beta=beta, W=[W.real, W.imag], m=m, Nt=Nt, Nth=Nth, q=[-1] * 6, spin=bs.spin,
                ph=bs.ph, cset="n6", pairs=PAIRS, lsres=[float(x) for x in res], rank=int(rank), ncol=int(A.shape[1]),
                note="pairs (x of n=0, y of n=1 positive parents); A0 A1 coefficient of h2 = 2 * sum")
    json.dump(meta, open(MD.DATA / ("X_%s.json" % tag), "w"), indent=1)
    print("W = w0 + w1 = %s; LS residual %s, rank %d/%d, nodes %.0f s, total %.0f s -> %s" % (
        np.round(W, 8), np.array2string(res, precision=2), rank, A.shape[1], tnode, time.time() - t0, tag), flush=True)
    H = strains(tag, len(PAIRS), chi, beta, W, m, workers)
    tot = 2 * H.sum(axis=0)
    for ip, (p, q) in enumerate(PAIRS):
        print("  pair %s%s: H44 %s  H54 %s" % (p, q, np.round(H[ip, 4], 9), np.round(H[ip, 5], 9)))
    print("  2*sum: H44 %s  H54 %s  H64 %s" % (np.round(tot[4], 9), np.round(tot[5], 9), np.round(tot[6], 9)))
    if chi == 0:
        print("  one_overtone H44(01)/(A0A1) = %s  |diff| %.1e" % (H44_R22, abs(tot[4] - H44_R22)))


if __name__ == "__main__":
    main()
