"""Second-order metric h~_xy (G'[h~] = -G''[x,y], unit normalization) of helicity pairs by a 2D spectral least-squares
solve of all 10 linearized Einstein equations in the h.n=0 gauge (see basis2d.py, opcoef.py)."""
import json
import time
import os
import numpy as np
import speedups  # noqa: F401  (benchmark: exact-arithmetic speedups of parents/angular jets)
from concurrent.futures import ProcessPoolExecutor
import jets as J
import modes as M
import kerr_np as KN
import parents as PA
import second as SE
import opcoef as OC
import basis2d as B2

TET = [("l", "l"), ("l", "n"), ("l", "m"), ("l", "mb"), ("n", "n"), ("n", "m"), ("n", "mb"), ("m", "m"), ("mb", "mb"), ("m", "mb")]
_MD = {}
DATA = __import__("pathlib").Path(__file__).resolve().parents[1] / "data"


def get_mode(chi, n=0):
    key = (chi, n)
    if key in _MD:
        return _MD[key]
    if chi > 0:
        d = json.load(open(DATA / "parents_chi0692.json"))[str(n)]
        w = complex(*d["w"])
        md = PA.Mode(chi, w)
        md.cU, md.cB = complex(*d["cU"]), complex(*d["cB"])
    else:
        guess = [0.3737 - 0.0890j, 0.3467 - 0.2739j][n]
        w, A0, ls0, b0 = M.qnm(0.0, 2, 2, n, -2, guess)
        md = PA.Mode(0.0, w)
        from t_chi0 import normalize
        normalize(md, 0.0)
    _MD[key] = md
    return md


def tetvals(K):
    return {nm: np.array([x.val for x in v]) for nm, v in zip(("l", "n", "m", "mb"), (K.l_u, K.n_u, K.m_u, K.mb_u))}


def project(T, tv):
    return np.array([tv[a] @ T @ tv[b] for a, b in TET])


def compset(cset):
    if cset == "g10":
        return OC.COMPS10, OC.SPIN10, OC.PH10
    return OC.COMPS, B2.SPIN, B2.PH


def node_work(args):
    chi, nmode, r0, th0, W, m, pairs, cset = args[:8]
    weyl = args[8] if len(args) > 8 else False
    comps = compset(cset)[0]
    C = OC.node_coeffs(chi, r0, th0, W, m, comps=comps)       # (6 d, nc, 4, 4)
    K = KN.Kerr(chi, r0, th0, 2, height=True)
    tv = tetvals(K)
    CI = np.array([[project(C[d, k], tv) for k in range(len(comps))] for d in range(6)])   # (6, nc, 10)
    S = []
    if pairs:
        md = get_mode(chi, 0)
        K = KN.Kerr(chi, r0, th0, 4, height=True)          # parents need 2 orders for reconstruction + 2 for G''
        Kc = KN.Kerr(chi, r0, th0, 4, conj=True, height=True)
        par = dict(PA.four(md, K, Kc))
        if nmode != 0:                                      # conjugated factors (U-, B-) from overtone nmode
            p3 = PA.four(get_mode(chi, nmode), K, Kc)
            par["U-"], par["B-"] = p3["U-"], p3["B-"]
        if os.environ.get("BENCHMARK_SLOW_G2", "0") == "1":
            need = sorted(set([p for p, q in pairs] + [q for p, q in pairs]))
            F = {k: SE.Field(K, *par[k]) for k in need}
            for p, q in pairs:
                G2 = SE.einstein2(K, F[p], F[q])
                S.append(-project(KN.vals(G2), tv))
        else:   # benchmark: vertex fast form, values only (= second.einstein2 to 3e-14, t_nodework.py)
            import tensor_vertex as T3
            for p, q in pairs:
                S.append(-project(T3.values(T3.einstein2(K, par[p], par[q], n=0)), tv))
    if weyl:
        C4, C4b = OC.weyl_coeffs(chi, r0, th0, W, m, comps)
        return CI, np.array(S), C4, C4b
    return CI, np.array(S)


def t_cut(bs, ucut):
    tt = np.linspace(0, 0.5, 20001)
    r = bs.r_of_t(tt)
    u = np.abs((r - bs.rp) / (r - bs.rm))
    return tt[np.argmax(u > ucut)]


def build(chi, beta, W, m, pairs, Nt, Nth, Mt, Mth, ucut=0.08, nmode=0, workers=int(os.environ.get('MIXED_WORKERS', '8')), q=(2, 2, 2, 2, 2, 2), cset="n6", weyl=False):
    comps, spin, ph = compset(cset)
    nc = len(comps)
    bs = B2.Basis(chi, beta, W, m, Nt, Nth, q, spin=spin, ph=ph)
    bs.cset = cset
    tc = t_cut(bs, ucut)
    j = np.arange(Mt)
    xg = np.cos((2 * j + 1) * np.pi / (2 * Mt))[::-1]
    tcol = tc + (1 - tc) * (xg + 1) / 2
    xl, wl = np.polynomial.legendre.leggauss(Mth)
    thcol = np.arccos(xl)[::-1]
    rcol = bs.r_of_t(tcol)
    jobs = [(chi, nmode, r0, th0, W, m, pairs, cset, weyl) for r0 in rcol for th0 in thcol]
    t0 = time.time()
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(node_work, jobs, chunksize=2))
    tnode = time.time() - t0
    CI = np.array([x[0] for x in res]).reshape(Mt, Mth, 6, nc, 10)
    S = np.array([x[1] for x in res]).reshape(Mt, Mth, len(pairs), 10) if pairs else None
    # basis Taylor coefficients (order 2)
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
    # A[(a,b,I), (k,i,j)] = sum_d CI[a,b,d,k,I] fr[k,a,i,p_d] gth[k,b,j,q_d]
    A = np.zeros((Mt, Mth, 10, nc, Nt, Nth), complex)
    for d, (p, qq) in enumerate(OC.MONO):
        A += np.einsum('abkI,kai,kbj->abIkij', CI[:, :, d], fr[:, :, :, p], gth[:, :, :, qq])
    A = A.reshape(Mt * Mth * 10, nc * Nt * Nth)
    Bm = S.transpose(0, 1, 3, 2).reshape(Mt * Mth * 10, len(pairs)) if pairs else None
    info = dict(tc=tc, tnode=tnode, tcol=tcol, thcol=thcol, rcol=rcol)
    if weyl:
        C4 = np.array([x[2] for x in res]).reshape(Mt, Mth, 6, nc)
        C4b = np.array([x[3] for x in res]).reshape(Mt, Mth, 6, nc)
        A4 = np.zeros((Mt, Mth, nc, Nt, Nth), complex)
        A4b = np.zeros((Mt, Mth, nc, Nt, Nth), complex)
        for d, (p, qq) in enumerate(OC.MONO):
            A4 += np.einsum('abk,kai,kbj->abkij', C4[:, :, d], fr[:, :, :, p], gth[:, :, :, qq])
            A4b += np.einsum('abk,kai,kbj->abkij', C4b[:, :, d], fr[:, :, :, p], gth[:, :, :, qq])
        info["A4"] = A4.reshape(Mt * Mth, nc * Nt * Nth)
        info["A4b"] = A4b.reshape(Mt * Mth, nc * Nt * Nth)
    return bs, A, Bm, info


def solve(A, Bm, rcond=1e-13, inplace=False):
    """Row/column-scaled LS. inplace=True scales A in place and restores it afterwards (no extra full copy)."""
    import scipy.linalg as sl
    rs = np.linalg.norm(A, axis=1)
    rs[rs == 0] = 1
    if inplace:
        A /= rs[:, None]
        As = A
    else:
        As = A / rs[:, None]
    cs = np.linalg.norm(As, axis=0)
    cs[cs == 0] = 1
    As /= cs[None, :]
    Bs = Bm / rs[:, None]
    X, resid, rank, sv = sl.lstsq(As, Bs, cond=rcond, lapack_driver='gelsy', overwrite_a=False)
    res = np.linalg.norm(As @ X - Bs, axis=0) / np.linalg.norm(Bs, axis=0)
    X = X / cs[:, None]
    if inplace:
        As *= cs[None, :]
        As *= rs[:, None]
    return X, res, rank


def field_jets(bs, X, r0, th0, N):
    """h_ab jets (lower indices) at (r0, th0) from coefficients X (6*Nt*Nth,)."""
    K = KN.Kerr(bs.chi, r0, th0, N, height=True)
    E = OC.structures(K)
    comps = compset(getattr(bs, "cset", "n6"))[0]
    Xr = X.reshape(len(comps), bs.Nt, bs.Nth)
    rj = J.Jet.var(r0, 0, N)
    tj = J.Jet.var(th0, 1, N)
    h = [[J.Jet.const(0.0, N)] * 4 for _ in range(4)]
    for k in range(len(comps)):
        fr = B2.univariate_coeffs(bs.radial_jets(k, rj), 0)      # (Nt, N+1)
        gt = B2.univariate_coeffs(bs.angular_jets(k, tj), 1)     # (Nth, N+1)
        c = np.einsum('ij,ip,jq->pq', Xr[k], fr, gt)
        c[np.add.outer(np.arange(N + 1), np.arange(N + 1)) > N] = 0
        u = J.Jet(c, N)
        h = [[h[a][b] + E[comps[k]][a][b] * u for b in range(4)] for a in range(4)]
    return K, h


def field_jets_all(bs, X, r0, th0, N):
    """h_ab jets for every column of X (shared basis evaluation)."""
    K = KN.Kerr(bs.chi, r0, th0, N, height=True)
    E = OC.structures(K)
    comps = compset(getattr(bs, "cset", "n6"))[0]
    nc = len(comps)
    rj = J.Jet.var(r0, 0, N)
    tj = J.Jet.var(th0, 1, N)
    frs = [B2.univariate_coeffs(bs.radial_jets(k, rj), 0) for k in range(nc)]
    gts = [B2.univariate_coeffs(bs.angular_jets(k, tj), 1) for k in range(nc)]
    mask = np.add.outer(np.arange(N + 1), np.arange(N + 1)) > N
    out = []
    for col in range(X.shape[1]):
        Xr = X[:, col].reshape(nc, bs.Nt, bs.Nth)
        h = [[J.Jet.const(0.0, N)] * 4 for _ in range(4)]
        for k in range(nc):
            c = np.einsum('ij,ip,jq->pq', Xr[k], frs[k], gts[k])
            c[mask] = 0
            u = J.Jet(c, N)
            h = [[h[a][b] + E[comps[k]][a][b] * u for b in range(4)] for a in range(4)]
        out.append(h)
    return out
