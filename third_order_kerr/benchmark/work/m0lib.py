"1D (psi4-route) second-order m=0 fields of the products x_a (n=na) * conj-side y_b (n=nb):\npairs PAIRS = (B+,U-), (U+,B-), (U+,U-), (B+,B-) with x in {U+,B+} of overtone na and y in {U-,B-} of overtone nb,\nW2 = w_na - conj(w_nb), m = 0, unit normalization G'[h~] = -G''[x,y] (mixed C4).\nRadial master: L_r R_l = -4 pi Q_l, Q = Sigma 2 rho^-4 T4[-G''/(8 pi)] (height factor removed), R = P f (scoping Path),\nH_L = sum_l f_l(1) b_L / (4 W^2) (scoping/same_sign normalization).  Grid and near-horizon fill: same_sign third_solver."
import os
import time
import numpy as np
import speedups  # noqa: F401  (benchmark: exact-arithmetic speedups of parents/angular jets)
from concurrent.futures import ProcessPoolExecutor
import jets as J
import modes as M
import kerr_np as KN
import parents as PA
import second as SE
import teuk as TK
import radial_m0 as RM
import metric2d as MD
import third_solver as TS
import tensor_vertex as T3

PAIRS = [("B+", "U-"), ("U+", "B-"), ("U+", "U-"), ("B+", "B-")]


def node_m0(args):
    chi, na, nb, r0, th0, fast = args[:6]
    bar = args[6] if len(args) > 6 else False
    outb = []
    K = KN.Kerr(chi, r0, th0, 6, height=True)
    Kc = KN.Kerr(chi, r0, th0, 6, conj=True, height=True)
    pa_ = PA.four(MD.get_mode(chi, na), K, Kc)
    pb_ = PA.four(MD.get_mode(chi, nb), K, Kc) if nb != na else pa_
    par = {"U+": pa_["U+"], "B+": pa_["B+"], "U-": pb_["U-"], "B-": pb_["B-"]}
    out = []
    for p, q in PAIRS:
        W2, m2 = par[p][1] + par[q][1], par[p][2] + par[q][2]
        if fast:
            G2 = T3.einstein2(K, par[p], par[q], n=2)
        else:
            G2 = SE.einstein2(K, SE.Field(K, *par[p]), SE.Field(K, *par[q]))
        T = [[x * (-1.0 / (8 * np.pi)) for x in row] for row in G2]
        out.append((K.Sig * 2 * (K.rho ** -4) * TK.T4_np(K, T, W2, m2)).val)
        if bar:      # psi4bar-type source: conj-world (m <-> mb) projection of the same T, rhob^-4 weight
            outb.append((Kc.Sig * 2 * (Kc.rho ** -4) * TK.T4_np(Kc, T, W2, m2)).val)
    return out + outb


def sources(chi, na, nb, grid, workers=None, fast=True, radii=None, bar=False):
    """Q [nr, nth, 4] (psi4-type) or [nr, nth, 8] (psi4 then psi4bar-type sources) when bar=True."""
    workers = workers or int(os.environ.get("BENCHMARK_WORKERS", "3"))
    radii = grid.radii() if radii is None else radii
    jobs = [(chi, na, nb, r0, t0, fast, bar) for r0 in radii for t0 in grid.th]
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with ProcessPoolExecutor(workers) as ex:
        vals = list(ex.map(node_m0, jobs, chunksize=4))
    return np.array(vals).reshape(len(radii), grid.nth, len(PAIRS) * (2 if bar else 1))


def omega2(chi, na, nb):
    return MD.get_mode(chi, na).w - np.conj(MD.get_mode(chi, nb).w)


def radial_g(grid, W, m, Q, l, fill=None, reflect=False):
    """Spheroidal projection of Q at all N Chebyshev nodes (near-horizon nodes filled as in same_sign third_solver.solve).
    reflect=True projects on S_l(pi - theta) (psi4bar of an m=0 field: conj-world operator = normal one with
    theta -> pi - theta, same radial operator).  Returns g [N, nch], operator A [N, N], spherical mixing (ls, b)."""
    pa = grid.pa
    fill = grid.fill if fill is None else fill
    Qfar, Qaux = Q[:grid.nfar], Q[grid.nfar:]
    Phi, lnfac = pa.Phi_and_lnP(W, -2, m)
    Phi_a, lnfac_a = RM.Path.Phi_and_lnP(grid._aux_path(), W, -2, m)
    A, ls, b, Sl = TS.spheroidal_values(-2, l, m, grid.chi * W, (np.pi - grid.th) if reflect else grid.th)
    norm = np.sum(grid.wq * Sl * Sl)
    Tl_far = np.einsum('rtc,t->rc', Qfar, grid.wq * Sl) / norm
    Tl_aux = np.einsum('rtc,t->rc', Qaux, grid.wq * Sl) / norm
    cs = M.leaver_c(W, grid.chi, -2, m, A)
    Aop = pa.operator(cs)
    g_far = -4 * np.pi * Tl_far * (np.exp(lnfac[~grid.near]) / Phi[~grid.near])[:, None]
    g_aux = -4 * np.pi * Tl_aux * (np.exp(lnfac_a) / Phi_a)[:, None]
    t_far, u_far = pa.t[~grid.near], grid.u_node[~grid.near]
    t_dat = np.concatenate([t_far, grid.t_aux])
    u_dat = np.concatenate([u_far, grid.u_aux])
    g_dat = np.concatenate([g_far, g_aux], axis=0)
    ufill, uhi, nf = fill[:3]
    ufill = max(ufill, grid.ucut)
    nch = Q.shape[2]
    g = np.zeros((grid.N, nch), complex)
    g[~grid.near] = g_far
    repl = grid.u_node < ufill
    sel = (u_dat >= ufill * (1 - 1e-12)) & (u_dat <= uhi * (1 + 1e-12))
    ta, tb = t_dat[sel].min(), t_dat[sel].max()
    xs = (2 * t_dat[sel] - (ta + tb)) / (tb - ta)
    xn = (2 * pa.t[repl] - (ta + tb)) / (tb - ta)
    nfv = min(nf, int(np.sum(sel)) - 3)
    if np.any(repl):
        for c in range(nch):
            ga = g_dat[sel, c]
            cr = np.polynomial.chebyshev.chebfit(xs, ga.real, nfv)
            ci = np.polynomial.chebyshev.chebfit(xs, ga.imag, nfv)
            g[repl, c] = np.polynomial.chebyshev.chebval(xn, cr) + 1j * np.polynomial.chebyshev.chebval(xn, ci)
    return g, Aop, ls, b


def solve_all(grid, W, m, Q, lmax, f0_target=None, wrow=10.0, fill=None, reflect=False):
    """Per l: plain square collocation solve (f0_target None) or LS with the horizon value imposed
    (f0_target[l] = array [nch]).  Returns dict l -> F [N, nch], f0 [nch], f1 [nch], and spherical H [nch, lmax+1]."""
    pa = grid.pa
    nch = Q.shape[2]
    w0row = _bary_row(pa.x, pa.wb, -1.0)
    out = {}
    H = np.zeros((nch, lmax + 1), complex)
    for l in range(max(2, abs(m)), lmax + 1):
        g, Aop, ls, b = radial_g(grid, W, m, Q, l, fill, reflect)
        if f0_target is None:
            F = np.linalg.solve(Aop, g)
        else:
            sc = np.linalg.norm(Aop, axis=1)
            Aa = np.vstack([Aop / sc[:, None], w0row[None, :] * wrow])
            F = np.zeros((grid.N, nch), complex)
            for c in range(nch):
                bb = np.concatenate([g[:, c] / sc, [f0_target[l][c] * wrow]])
                F[:, c] = np.linalg.lstsq(Aa, bb, rcond=None)[0]
        f1 = np.array([RM.bary_eval(pa.x, pa.wb, F[:, c], 1.0) for c in range(nch)])
        f0 = np.array([RM.bary_eval(pa.x, pa.wb, F[:, c], -1.0) for c in range(nch)])
        res = np.linalg.norm(Aop @ F - g, axis=0) / np.maximum(np.linalg.norm(g, axis=0), 1e-300)
        out[l] = dict(F=F, f0=f0, f1=f1, res=res)
        for L, bL in zip(ls, b):
            if L <= lmax:
                H[:, int(L)] += f1 / (4 * W * W) * bL
    return out, H


def _bary_row(x, wb, x0):
    q = wb / (x0 - x)
    return q / np.sum(q)
