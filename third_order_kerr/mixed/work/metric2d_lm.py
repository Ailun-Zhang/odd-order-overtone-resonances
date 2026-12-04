"""Low-memory version of metric2d.build(weyl=True) + metric2d.solve for large m=0 resolutions (e.g. 104x18).
Same node work, same rows, same scaling and the same gelsy LS as metric2d; differences:
 - the matrix is assembled directly into AT (ncol x nrows, C order), so AT.T is the Fortran-ordered LS matrix with rows
   [Einstein (Mt*Mth*10) | ww*psi4 rows (Mt*Mth) | ww*psi4bar rows (Mt*Mth)]; assembly loops over the radial node index,
   so temporaries are 1/Mt of the matrix;
 - row/column norms are computed in blocks and the scaling is done in place;
 - lstsq overwrites the matrix (no internal copy); residuals are evaluated on every `stride`-th row (copied before the solve).
Peak memory ~ 1.15 x the matrix instead of ~2.4 x."""
import os
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import jets as J
import basis2d as B2
import opcoef as OC
import metric2d as MD


def build_lm(chi, beta, W, m, pairs, Nt, Nth, Mt, Mth, ucut=0.08, nmode=0, workers=int(os.environ.get('MIXED_WORKERS', '8')),
             q=(2, 2, 2, 2, 2, 2), cset="n6", ww=1.0, res=None, weyl=True):
    comps, spin, ph = MD.compset(cset)
    nc = len(comps)
    bs = B2.Basis(chi, beta, W, m, Nt, Nth, q, spin=spin, ph=ph)
    bs.cset = cset
    tc = MD.t_cut(bs, ucut)
    j = np.arange(Mt)
    xg = np.cos((2 * j + 1) * np.pi / (2 * Mt))[::-1]
    tcol = tc + (1 - tc) * (xg + 1) / 2
    xl, wl = np.polynomial.legendre.leggauss(Mth)
    thcol = np.arccos(xl)[::-1]
    rcol = bs.r_of_t(tcol)
    t0 = time.time()
    if res is None:
        jobs = [(chi, nmode, r0, th0, W, m, pairs, cset, weyl) for r0 in rcol for th0 in thcol]
        os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        with ProcessPoolExecutor(workers, mp_context=__import__('multiprocessing').get_context('spawn')) as ex:  # spawn on every OS (Linux fork would inherit the parent's BLAS threads)
            res = list(ex.map(MD.node_work, jobs, chunksize=2))
    tnode = time.time() - t0
    CI = np.array([x[0] for x in res]).reshape(Mt, Mth, 6, nc, 10)
    S = np.array([x[1] for x in res]).reshape(Mt, Mth, len(pairs), 10)
    if weyl:
        C4 = np.array([x[2] for x in res]).reshape(Mt, Mth, 6, nc)
        C4b = np.array([x[3] for x in res]).reshape(Mt, Mth, 6, nc)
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
    nE, n4 = Mt * Mth * 10, (Mt * Mth if weyl else 0)
    ncol = nc * Nt * Nth
    AT = np.zeros((ncol, nE + 2 * n4), complex)
    ATE = AT[:, :nE].reshape(nc, Nt, Nth, Mt, Mth, 10)
    if weyl:
        AT4 = AT[:, nE:nE + n4].reshape(nc, Nt, Nth, Mt, Mth)
        AT4b = AT[:, nE + n4:].reshape(nc, Nt, Nth, Mt, Mth)
    for a in range(Mt):
        for d, (p, qq) in enumerate(OC.MONO):
            ATE[:, :, :, a] += np.einsum('bkI,ki,kbj->kijbI', CI[a, :, d], fr[:, a, :, p], gth[:, :, :, qq])
            if weyl:
                AT4[:, :, :, a] += ww * np.einsum('bk,ki,kbj->kijb', C4[a, :, d], fr[:, a, :, p], gth[:, :, :, qq])
                AT4b[:, :, :, a] += ww * np.einsum('bk,ki,kbj->kijb', C4b[a, :, d], fr[:, a, :, p], gth[:, :, :, qq])
    Bm = S.transpose(0, 1, 3, 2).reshape(nE, len(pairs))
    info = dict(tc=tc, tnode=tnode, tcol=tcol, thcol=thcol, rcol=rcol, nE=nE, n4=n4)
    return bs, AT, Bm, info


def solve_lm(AT, Bfull, nE, rcond=1e-13, stride=7, block=2048):
    """LS for A = AT.T (rows = AT columns). Destroys AT. Returns X, sampled LS residual, sampled Einstein-row residual, rank."""
    import scipy.linalg as sl
    ncol, nrow = AT.shape
    rs = np.empty(nrow)
    for j0 in range(0, nrow, block):
        rs[j0:j0 + block] = np.linalg.norm(AT[:, j0:j0 + block], axis=0)
    rs[rs == 0] = 1
    AT /= rs[None, :]
    cs = np.empty(ncol)
    for i0 in range(0, ncol, block):
        cs[i0:i0 + block] = np.linalg.norm(AT[i0:i0 + block], axis=1)
    cs[cs == 0] = 1
    AT /= cs[:, None]
    Bs = Bfull / rs[:, None]
    idx = np.arange(0, nrow, stride)
    Asamp = AT[:, idx].T.copy()
    Bsamp = Bs[idx]
    driver = os.environ.get("MIXED_LSDRIVER", "gelsy")
    if driver == "qr":
        # unpivoted Householder QR (blocked, BLAS-3): A = QR in place; X = R^-1 (Q^H B)[:n]; exact LS residual = |(Q^H B)[n:]|
        from scipy.linalg import lapack as LP
        A = AT.T
        m, n = A.shape
        lw = max(int(np.real(LP.zgeqrf_lwork(m, n)[0])), 1)
        qr, tau, work, info = LP.zgeqrf(A, lwork=lw, overwrite_a=1)
        assert info == 0 and np.shares_memory(qr, AT), "zgeqrf copied the matrix or failed (info %d)" % info
        C = np.asfortranarray(Bs)
        cq, work, info = LP.zunmqr(b'L', b'C', qr, tau, C, -1)
        cq, work, info = LP.zunmqr(b'L', b'C', qr, tau, C, max(int(np.real(work[0])), 1), overwrite_c=1)
        assert info == 0
        X, info = LP.ztrtrs(qr, np.asfortranarray(cq[:n]), lower=0, lda=m)
        assert info == 0, "R is singular (ztrtrs info %d)" % info
        d = np.abs(np.diagonal(qr[:n, :n]))
        rank = int(np.sum(d > rcond * d.max()))
        print("qr driver: exact LS res", np.array2string(np.linalg.norm(cq[n:], axis=0) / np.linalg.norm(Bs, axis=0), precision=2),
              "min/max |diag R| %.1e" % (d.min() / d.max()), flush=True)
    else:
        X, resid, rank, sv = sl.lstsq(AT.T, Bs, cond=rcond, lapack_driver='gelsy', overwrite_a=True, check_finite=False)
    R = Asamp @ X - Bsamp
    res = np.linalg.norm(R, axis=0) / np.linalg.norm(Bsamp, axis=0)
    e = idx < nE
    eres = np.linalg.norm(R[e], axis=0) / np.linalg.norm(Bsamp[e], axis=0)
    return X / cs[:, None], res, eres, rank
