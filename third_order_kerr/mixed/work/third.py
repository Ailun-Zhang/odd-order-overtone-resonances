'Third-order helicity channels of I0 I0 conj(I_n3): (2,2) H- strains per ordered channel (x1, x2, x3).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import json
import time
import os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import jets as J
import modes as M
if __import__('os').environ.get('MIXED_SPEEDUPS', '0') == '1':
    import jet_acceleration  # noqa: F401  (benchmark: exact caching/vectorization of swsh_jet, radial_jet)
import kerr_np as KN
import parents as PA
import teuk as TK
import cubic as CU
import tensor_vertex as T3
import metric2d as MD
import basis2d as B2
import radial_m0 as RM

CHANNELS = [("U+", "U+", "U-"), ("U+", "U+", "B-"), ("U+", "B+", "U-"), ("U+", "B+", "B-"), ("B+", "B+", "U-"), ("B+", "B+", "B-")]
M0PAIRS = [("B+", "U-"), ("U+", "B-"), ("U+", "U-"), ("B+", "B-")]
M4PAIRS = [("U+", "U+"), ("U+", "B+"), ("B+", "B+")]
_CACHE = {}


def load2(chi, beta, sector, tag, n3):
    """Rebuild the basis and load coefficients of a 2D second-order solution."""
    key = (chi, beta, sector, tag, n3)
    if key in _CACHE:
        return _CACHE[key]
    meta = json.load(open(MD.DATA / ("X_%s.json" % tag)))
    X = np.load(MD.DATA / ("X_%s.npy" % tag))
    bs = B2.Basis(chi, meta["beta"], complex(*meta["W"]), meta["m"], meta["Nt"], meta["Nth"], tuple(meta["q"]),
                  spin=meta["spin"], ph=meta["ph"])
    bs.cset = meta["cset"]
    _CACHE[key] = (bs, X, meta)
    return _CACHE[key]


def node(args):
    chi, n3, r0, th0, tag0, tag4, beta = args
    N = 6
    md0 = MD.get_mode(chi, 0)
    md3 = MD.get_mode(chi, n3)
    K = KN.Kerr(chi, r0, th0, N, height=True)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=True)
    p0 = PA.four(md0, K, Kc)
    p3 = PA.four(md3, K, Kc) if n3 != 0 else p0
    if os.environ.get("MIXED_FAST", "1") == "1":
        par = {"U+": p0["U+"], "B+": p0["B+"], "U-": p3["U-"], "B-": p3["B-"]}
    else:
        par = {"U+": CU.F(K, *p0["U+"]), "B+": CU.F(K, *p0["B+"]), "U-": CU.F(K, *p3["U-"]), "B-": CU.F(K, *p3["B-"])}
    bs0, X0, m0 = load2(chi, beta, "m0", tag0, n3)
    bs4, X4, m4 = load2(chi, beta, "m4", tag4, 0)
    h2 = {}
    fast = os.environ.get("MIXED_FAST", "1") == "1"
    for (bsx, Xx, mx) in [(bs0, X0, m0), (bs4, X4, m4)]:
        hs = MD.field_jets_all(bsx, Xx, r0, th0, N)
        for ip, (p, q) in enumerate(mx["pairs"]):
            fx = (hs[ip], bsx.W, bsx.m) if fast else CU.F(K, hs[ip], bsx.W, bsx.m)
            h2[(p, q)] = h2[(q, p)] = fx
    out = []
    fast = os.environ.get("MIXED_FAST", "1") == "1"
    for (x1, x2, x3) in CHANNELS:
        a, b, c = par[x1], par[x2], par[x3]
        W3 = sum(f[1] if isinstance(f, tuple) else f.W for f in (a, b, c))
        m3 = sum(f[2] if isinstance(f, tuple) else f.m for f in (a, b, c))
        if fast:      # vertex module (validated against cubic.py to 2.4e-12), n=2 for T4
            S = T3.channel_source(K, a, b, c, h2[(x2, x3)], h2[(x1, x3)], h2[(x1, x2)], n=2)
        else:
            S = CU.einstein3(K, a, b, c)
            S = [[x * (-3.0) for x in row] for row in S]
            for (u, v, w) in [(a, h2[(x2, x3)], None), (b, h2[(x1, x3)], None), (c, h2[(x1, x2)], None)]:
                G2 = CU.einstein2(K, u, v, vac=(True, False))
                S = CU._add(S, G2, -2.0)
        T = [[x * (1.0 / (8 * np.pi)) for x in row] for row in S]
        T4 = TK.T4_np(K, T, W3, m3)
        out.append((K.Sig * 2 * (K.rho ** -4) * T4).val)
    return out


def run(chi, n3, beta, Nt3, nth3, lmax, tag0, tag4, workers=int(os.environ.get('MIXED_WORKERS', '8'))):
    md0, md3 = MD.get_mode(chi, 0), MD.get_mode(chi, n3)
    W3, m3 = 2 * md0.w - np.conj(md3.w), 2
    x, wq = np.polynomial.legendre.leggauss(nth3)
    th = np.arccos(x)
    pa = RM.Path(chi, beta, Nt3)
    UCUT = float(os.environ.get("MIXED_UCUT", "0.08"))
    ULO = float(os.environ.get("MIXED_ULO", str(UCUT)))
    UHI = float(os.environ.get("MIXED_UHI", "0.6"))
    near = np.abs(pa.u) < UCUT
    tt = np.linspace(0, 1, 4001)
    Rt = (1 / pa.rp) * (1 - tt) * np.exp(1j * pa.beta * tt)
    ut = (1 - pa.rp * Rt) / (1 - pa.rm * Rt)
    ta = tt[np.argmin(np.abs(np.abs(ut) - ULO))]
    tb = tt[np.argmin(np.abs(np.abs(ut) - UHI))]
    naux = int(os.environ.get("MIXED_NAUX", "12"))
    ndeg = int(os.environ.get("MIXED_DEG", str(naux - 3)))
    t_aux = ta + (tb - ta) * (1 - np.cos(np.pi * np.arange(naux) / (naux - 1))) / 2
    R_aux = (1 / pa.rp) * (1 - t_aux) * np.exp(1j * pa.beta * t_aux)
    r_nodes = list(pa.r[~near]) + list(1 / R_aux)
    t0 = time.time()
    jobs = [(chi, n3, r0, t_, tag0, tag4, beta) for r0 in r_nodes for t_ in th]
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with ProcessPoolExecutor(workers, mp_context=__import__('multiprocessing').get_context('spawn')) as ex:  # spawn on every OS (Linux fork would inherit the parent's BLAS threads)
        vals = list(ex.map(node, jobs, chunksize=1))
    Q = np.array(vals).reshape(len(r_nodes), nth3, len(CHANNELS))
    tnode = time.time() - t0
    nfar = int(np.sum(~near))
    Qfar, Qaux = Q[:nfar], Q[nfar:]
    Phi, lnfac = pa.Phi_and_lnP(W3, -2, m3)
    class _P: pass
    aux = _P(); aux.chi, aux.rp, aux.rm, aux.r = chi, pa.rp, pa.rm, 1 / R_aux
    aux.u = (1 - pa.rp * R_aux) / (1 - pa.rm * R_aux)
    Phi_a, lnfac_a = RM.Path.Phi_and_lnP(aux, W3, -2, m3)
    spher = {l: M.spheroidal(-2, l, m3, chi * W3) for l in range(2, lmax + 1)}
    res = dict(chi=chi, n3=n3, beta=beta, Nt3=Nt3, nth3=nth3, tag0=tag0, tag4=tag4, W3=[W3.real, W3.imag], channels={},
               fill=dict(UCUT=UCUT, ULO=ULO, UHI=UHI, naux=naux, ndeg=ndeg))
    for ic, ch in enumerate(CHANNELS):
        H = np.zeros(lmax + 1, complex)
        for l in range(2, lmax + 1):
            A, ls, b = spher[l]
            Sl = np.array([M.spheroidal_jet(-2, m3, ls, b, J.Jet.var(t_, 1, 1)).val for t_ in th])
            norm = np.sum(wq * Sl * Sl)
            g = np.zeros(Nt3, complex)
            g[~near] = -4 * np.pi * ((Qfar[:, :, ic] * (wq * Sl)).sum(axis=1) / norm) * np.exp(lnfac[~near]) / Phi[~near]
            g_aux = -4 * np.pi * ((Qaux[:, :, ic] * (wq * Sl)).sum(axis=1) / norm) * np.exp(lnfac_a) / Phi_a
            xs = (2 * t_aux - (ta + tb)) / (tb - ta)
            cr = np.polynomial.chebyshev.chebfit(xs, g_aux.real, ndeg)
            ci = np.polynomial.chebyshev.chebfit(xs, g_aux.imag, ndeg)
            xn = (2 * pa.t[near] - (ta + tb)) / (tb - ta)
            g[near] = np.polynomial.chebyshev.chebval(xn, cr) + 1j * np.polynomial.chebyshev.chebval(xn, ci)
            cs = M.leaver_c(W3, chi, -2, m3, A)
            f, f1, f0 = pa.solve(cs, g)
            for L, bL in zip(ls, b):
                if L <= lmax:
                    H[int(L)] += f1 / (4 * W3 * W3) * bL
        res["channels"]["".join(c[0] for c in ch)] = [[H[L].real, H[L].imag] for L in range(lmax + 1)]
    res["tnode"] = tnode
    return res


if __name__ == "__main__":
    chi, n3, beta = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    Nt3, nth3, lmax = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    tag0, tag4 = sys.argv[7], sys.argv[8]
    res = run(chi, n3, beta, Nt3, nth3, lmax, tag0, tag4)
    out = MD.DATA / ("third_chi%.4f_n%d_b%d_N%d_th%d_%s%s.json" % (chi, n3, int(beta), Nt3, nth3, tag0, os.environ.get("MIXED_SUFFIX", "")))
    json.dump(res, open(out, "w"), indent=1)
    tot = 0
    for k, v in res["channels"].items():
        H = np.array(v); H = H[:, 0] + 1j * H[:, 1]
        mult = 2 if k[0] != k[1] else 1
        tot = tot + mult * H
        print("%s x%d  (2,2) %s  (3,2) %s" % (k, mult, np.round(H[2], 10), np.round(H[3], 10)))
    print("EEE total (2,2) %s  (3,2) %s   nodes %.0fs" % (np.round(tot[2], 10), np.round(tot[3], 10), res["tnode"]))
