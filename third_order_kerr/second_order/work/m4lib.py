'M4lib.'
import json
import time
import numpy as np
import scipy.linalg as sl
from concurrent.futures import ProcessPoolExecutor
import jets as J
import modes as M
import kerr_np as KN
import parents as PA
import reconstruct as RC
import second as SE
import opcoef as OC
import basis2d as B2
import metric2d as MD
import teuk as TK
import radial_m0 as RM

PAIRS = [("U+", "U+"), ("U+", "B+"), ("B+", "B+")]
DATA = MD.DATA

# Spawned solver processes use single-threaded BLAS.
import os as _os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ[_k] = "1"


def plus_parents(md, K, Kc):
    """U+ and B+ exactly as parents.four (analytic in r): {name: (h, W, m)}."""
    w, m = md.w, md.m
    Rq = M.radial_jet(w, md.chi, 2, m, md.an_p, K.r, K.height)
    Sq = M.spheroidal_jet(2, m, md.lsp, md.bp, K.th)
    Sm_c = M.spheroidal_jet(2, -m, md.lspm, np.conj(md.bpm), K.th)
    hB = RC.org_metric(K, Rq * Sq, w, m)
    hU = RC.org_metric(Kc, Rq * Sm_c, w, m)
    return {"B+": ([[x * md.cB for x in row] for row in hB], w, m),
            "U+": ([[x * md.cU for x in row] for row in hU], w, m)}


def source_tet(chi, r0, th0, N=4):
    """-G''[p,q] tetrad projections (10 comps, metric2d.TET order) for the three PAIRS at a node; parents at jet order N."""
    md = MD.get_mode(chi, 0)
    K = KN.Kerr(chi, r0, th0, N, height=True)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=True)
    par = plus_parents(md, K, Kc)
    F = {k: SE.Field(K, *par[k]) for k in ("U+", "B+")}
    tv = MD.tetvals(K)
    return np.array([-MD.project(KN.vals(SE.einstein2(K, F[p], F[q])), tv) for p, q in PAIRS])


def node_work(args):
    chi, r0, th0, W, m, cset, want_src = args
    comps = MD.compset(cset)[0]
    C = OC.node_coeffs(chi, r0, th0, W, m, comps=comps)
    tv = MD.tetvals(KN.Kerr(chi, r0, th0, 2, height=True))
    CI = np.array([[MD.project(C[d, k], tv) for k in range(len(comps))] for d in range(6)])
    S = source_tet(chi, r0, th0) if want_src else np.zeros((0, 10), complex)
    return CI, S


def build(chi, beta, Nt, Nth, cset="n6", workers=8, Mtfac=1.4, Mthadd=3, ucut=0.08, q=-1, save_nodes=None):
    md = MD.get_mode(chi, 0)
    W, m = 2 * md.w, 4
    comps, spin, ph = MD.compset(cset)
    nc = len(comps)
    Mt, Mth = int(Mtfac * Nt), Nth + Mthadd
    bs = B2.Basis(chi, beta, W, m, Nt, Nth, (q,) * nc, spin=spin, ph=ph)
    bs.cset = cset
    tc = MD.t_cut(bs, ucut)
    j = np.arange(Mt)
    xg = np.cos((2 * j + 1) * np.pi / (2 * Mt))[::-1]
    tcol = tc + (1 - tc) * (xg + 1) / 2
    xl, wl = np.polynomial.legendre.leggauss(Mth)
    thcol = np.arccos(xl)[::-1]
    rcol = bs.r_of_t(tcol)
    jobs = [(chi, r0, th0, W, m, cset, True) for r0 in rcol for th0 in thcol]
    t0 = time.time()
    with ProcessPoolExecutor(nworkers(workers)) as ex:
        res = list(ex.map(node_work, jobs, chunksize=2))
    tnode = time.time() - t0
    CI = np.array([x[0] for x in res]).reshape(Mt, Mth, 6, nc, 10)
    S = np.array([x[1] for x in res]).reshape(Mt, Mth, len(PAIRS), 10)
    del res
    if save_nodes:
        np.savez(save_nodes, CI=CI, S=S, tcol=tcol, thcol=thcol, rcol=rcol, chi=chi, beta=beta, Nt=Nt, Nth=Nth, cset=cset,
                 Mt=Mt, Mth=Mth, q=q, ucut=ucut, tc=tc, tnode=tnode)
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
    tmp = np.empty_like(A)
    for d, (p, qq) in enumerate(OC.MONO):
        np.einsum('abkI,kai,kbj->abIkij', CI[:, :, d], fr[:, :, :, p], gth[:, :, :, qq], out=tmp)
        A += tmp
    del tmp
    A = A.reshape(Mt * Mth * 10, nc * Nt * Nth)
    Bm = S.transpose(0, 1, 3, 2).reshape(Mt * Mth * 10, len(PAIRS))
    info = dict(tc=tc, tnode=tnode, tcol=tcol, thcol=thcol, rcol=rcol, Mt=Mt, Mth=Mth, W=W, m=m)
    return bs, A, Bm, info


def solve(A, Bm, rcond=1e-13):
    """Same scaling and driver as metric2d.solve, in place on A (A is overwritten by its scaled version)."""
    rs = np.linalg.norm(A, axis=1)
    rs[rs == 0] = 1
    A /= rs[:, None]
    B = Bm / rs[:, None]
    cs = np.linalg.norm(A, axis=0)
    cs[cs == 0] = 1
    A /= cs[None, :]
    Y, _, rank, sv = sl.lstsq(A, B, cond=rcond, lapack_driver='gelsy')
    res = np.linalg.norm(A @ Y - B, axis=0) / np.linalg.norm(B, axis=0)
    return Y / cs[:, None], res, rank


def tag_of(chi, beta, Nt, Nth, cset="n6", ucut=0.08):
    suf = "" if abs(ucut - 0.08) < 1e-12 else "_u%02d" % int(round(100 * ucut))
    return "%s_m4_n0_chi%.4f_b%d_N%d_%d%s" % (cset, chi, int(beta), Nt, Nth, suf)


def load(tag):
    meta = json.load(open(DATA / ("X_%s.json" % tag)))
    X = np.load(DATA / ("X_%s.npy" % tag))
    bs = B2.Basis(meta["chi"], meta["beta"], complex(*meta["W"]), meta["m"], meta["Nt"], meta["Nth"], tuple(meta["q"]),
                  spin=meta["spin"], ph=meta["ph"])
    bs.cset = meta["cset"]
    return bs, X, meta


def nworkers(req=None):
    """Return the requested pool size up to the METRIC_WORKERS limit (default 5)."""
    cap = int(_os.environ.get("METRIC_WORKERS", "5"))
    return cap if req is None else max(1, min(int(req), cap))


# ------------------------------------------------------------------ diagnostics
def psi0_jet(K, h, W, m, U=None):
    """psi0 = -dR_abcd l^a m^b l^c m^d (h*Riemann terms vanish for type D in the Kinnersley frame), as teuk.psi4_jet."""
    if U is None:
        U = K.cov2(K.cov1(h, W, m), W, m)
    l, mm = K.l_u, K.m_u
    acc = J.Jet.const(0.0, K.N)
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    co = l[a] * mm[b] * l[c] * mm[d]
                    if not np.any(co.c):
                        continue
                    acc = acc + co * 0.5 * (U[c][b][a][d] - U[c][a][b][d] - U[d][b][a][c] + U[d][a][b][c])
    return -1.0 * acc


def einstein_res_point(args):
    """Exact-jet residual of G'[h~] = -G''[x,y] at (t, th0) for all columns of X: (rel. max-abs residual, |S|max) per pair."""
    tag, tt, th0 = args
    bs, X, meta = load(tag)
    r0 = bs.r_of_t(tt)
    S = source_tet(bs.chi, r0, th0)
    out = []
    for ip in range(X.shape[1]):
        K, h = MD.field_jets(bs, X[:, ip], r0, th0, 2)
        G, _ = TK.einstein1_jets(K, h, bs.W, bs.m)
        lhs = MD.project(KN.vals(G), MD.tetvals(K))
        sc = max(np.abs(S[ip]).max(), 1e-300)
        out.append((np.abs(lhs - S[ip]).max() / sc, np.abs(S[ip]).max()))
    return out


def einstein_res_point2(args):
    """As einstein_res_point, plus a backward-error measure: |G'[h~]-S|_max / max_I sum_k |G'[E^k u_k]_I| (residual relative
    to the size of the individual terms of the operator applied to the solution).  Returns per pair (rel_S, rel_terms, |S|)."""
    tag, tt, th0 = args
    bs, X, meta = load(tag)
    r0 = bs.r_of_t(tt)
    S = source_tet(bs.chi, r0, th0)
    comps = MD.compset(bs.cset)[0]
    out = []
    for ip in range(X.shape[1]):
        K, h = MD.field_jets(bs, X[:, ip], r0, th0, 2)
        tv = MD.tetvals(K)
        G, _ = TK.einstein1_jets(K, h, bs.W, bs.m)
        lhs = MD.project(KN.vals(G), tv)
        # split h into its tetrad-component pieces E^k u_k (u_k = h(e_a, e_b) for the component's tetrad pair)
        E = OC.structures(K)
        vec = {"l": K.l_u, "n": K.n_u, "m": K.m_u, "mb": K.mb_u}
        terms = np.zeros(10)
        for nm in comps:
            a_, b_ = {"ll": ("l", "l"), "lm": ("l", "m"), "lmb": ("l", "mb"), "mm": ("m", "m"), "mbmb": ("mb", "mb"),
                      "mmb": ("m", "mb"), "ln": ("l", "n"), "nn": ("n", "n"), "nm": ("n", "m"), "nmb": ("n", "mb")}[nm]
            u = J.Jet.const(0.0, K.N)
            for a in range(4):
                for b in range(4):
                    co = vec[a_][a] * vec[b_][b]
                    if np.any(co.c):
                        u = u + co * h[a][b]
            hk = [[E[nm][a][b] * u for b in range(4)] for a in range(4)]
            Gk, _ = TK.einstein1_jets(K, hk, bs.W, bs.m)
            terms += np.abs(MD.project(KN.vals(Gk), tv))
        res = np.abs(lhs - S[ip]).max()
        out.append((res / max(np.abs(S[ip]).max(), 1e-300), res / max(terms.max(), 1e-300), np.abs(S[ip]).max()))
    return out


def weyl_point(args):
    """(rho^-4 psi4, psi0, tetrad components of h) at (t, th0), height factor removed, for every column of X."""
    tag, tt, th0 = args
    bs, X, meta = load(tag)
    r0 = bs.r_of_t(tt)
    out = []
    for ip in range(X.shape[1]):
        K, h = MD.field_jets(bs, X[:, ip], r0, th0, 2)
        U = K.cov2(K.cov1(h, bs.W, bs.m), bs.W, bs.m)
        p4 = (TK.psi4_jet(K, h, bs.W, bs.m, U) * K.rho ** -4).val
        p0 = psi0_jet(K, h, bs.W, bs.m, U).val
        hv = MD.project(KN.vals(h), MD.tetvals(K))
        out.append((p4, p0, hv))
    return out


def jets_point(args):
    """Tetrad components of h (values) and BL-component jets (order N) at (t, th0) for all columns."""
    tag, tt, th0, N = args
    bs, X, meta = load(tag)
    r0 = bs.r_of_t(tt)
    out = []
    for ip in range(X.shape[1]):
        K, h = MD.field_jets(bs, X[:, ip], r0, th0, N)
        out.append(np.array([[h[a][b].c for b in range(4)] for a in range(4)]))
    return out


def strain(tag, lmax=8, nth=20, ta=0.3, Mx=32, workers=None, return_f=False):
    """(L,4) H- strains of every column: psi4 projected on -2S_l4(chi W) at Chebyshev-Gauss nodes in t on [ta, 1),
    continued to t = 1 by barycentric interpolation; H_L = sum_l f_l(1) b_L / (4 W^2) (scoping/mixed normalization)."""
    bs, X, meta = load(tag)
    chi, W, m = bs.chi, bs.W, bs.m
    x, wb, D = RM.cheb_gauss(Mx)
    ts = ta + (1 - ta) * (x + 1) / 2
    xl, wq = np.polynomial.legendre.leggauss(nth)
    th = np.arccos(xl)
    jobs = [(tag, tt, t_) for tt in ts for t_ in th]
    with ProcessPoolExecutor(nworkers(workers)) as ex:
        vals = list(ex.map(weyl_point, jobs, chunksize=2))
    P4 = np.array([[v[ip][0] for ip in range(X.shape[1])] for v in vals]).reshape(Mx, nth, X.shape[1])
    pa = RM.Path(chi, meta["beta"], 4)
    r = bs.r_of_t(ts)

    class _P:
        pass
    aux = _P(); aux.chi, aux.rp, aux.rm, aux.r = chi, pa.rp, pa.rm, r
    aux.u = (r - pa.rp) / (r - pa.rm)
    Phi, lnfac = RM.Path.Phi_and_lnP(aux, W, -2, m)
    F = P4 * np.exp(lnfac)[:, None, None]
    H = np.zeros((X.shape[1], lmax + 1), complex)
    fl_all = {}
    for l in range(max(2, abs(m)), lmax + 1):
        A, ls, b = M.spheroidal(-2, l, m, chi * W)
        Sl = np.array([M.spheroidal_jet(-2, m, ls, b, J.Jet.var(t_, 1, 1)).val for t_ in th])
        fl = np.einsum('atp,t->ap', F, wq * Sl) / np.sum(wq * Sl * Sl)
        fl_all[l] = fl
        for ip in range(X.shape[1]):
            f1 = RM.bary_eval(x, wb, fl[:, ip], 1.0)
            for L, bL in zip(ls, b):
                if L <= lmax:
                    H[ip, int(L)] += f1 / (4 * W * W) * bL
    if return_f:
        return H, ts, fl_all
    return H


def assemble_from_nodes(path):
    """Rebuild (bs, A, Bm, info) of a saved build (nodes_<tag>.npz) without any node work."""
    d = np.load(path, allow_pickle=False)
    chi, beta, Nt, Nth = float(d["chi"]), float(d["beta"]), int(d["Nt"]), int(d["Nth"])
    cset = str(d["cset"])
    md = MD.get_mode(chi, 0)
    W, m = 2 * md.w, 4
    comps, spin, ph = MD.compset(cset)
    nc = len(comps)
    bs = B2.Basis(chi, beta, W, m, Nt, Nth, (int(d["q"]),) * nc, spin=spin, ph=ph)
    bs.cset = cset
    CI, S, rcol, thcol = d["CI"], d["S"], d["rcol"], d["thcol"]
    Mt, Mth = len(rcol), len(thcol)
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
    tmp = np.empty_like(A)
    for dd, (p, qq) in enumerate(OC.MONO):
        np.einsum('abkI,kai,kbj->abIkij', CI[:, :, dd], fr[:, :, :, p], gth[:, :, :, qq], out=tmp)
        A += tmp
    del tmp
    A = A.reshape(Mt * Mth * 10, nc * Nt * Nth)
    Bm = S.transpose(0, 1, 3, 2).reshape(Mt * Mth * 10, S.shape[2])
    info = dict(tc=float(d["tc"]), tcol=d["tcol"], thcol=thcol, rcol=rcol, Mt=Mt, Mth=Mth, W=W, m=m)
    return bs, A, Bm, info


def field_jets_multi(bs, X, r0, th0, N):
    """Same as metric2d.field_jets for ALL columns of X at once (the basis jets are built once): returns K and a list of
    h (4x4 nested Jets, lower BL indices, height factor removed), one per column."""
    K = KN.Kerr(bs.chi, r0, th0, N, height=True)
    E = OC.structures(K)
    comps = MD.compset(getattr(bs, "cset", "n6"))[0]
    nc, npair = len(comps), X.shape[1]
    Xr = X.reshape(nc, bs.Nt, bs.Nth, npair)
    rj = J.Jet.var(r0, 0, N)
    tj = J.Jet.var(th0, 1, N)
    mask = np.add.outer(np.arange(N + 1), np.arange(N + 1)) > N
    hs = [[[J.Jet.const(0.0, N)] * 4 for _ in range(4)] for _ in range(npair)]
    for k in range(nc):
        fr = B2.univariate_coeffs(bs.radial_jets(k, rj), 0)      # (Nt, N+1)
        gt = B2.univariate_coeffs(bs.angular_jets(k, tj), 1)     # (Nth, N+1)
        call = np.einsum('ijc,ip,jq->cpq', Xr[k], fr, gt)
        for ip in range(npair):
            c = call[ip].copy()
            c[mask] = 0
            u = J.Jet(c, N)
            hs[ip] = [[hs[ip][a][b] + E[comps[k]][a][b] * u for b in range(4)] for a in range(4)]
    return K, hs
