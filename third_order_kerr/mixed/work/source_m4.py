"""m=4 second-order (L,4) strains of the helicity pairs U+U+, U+B+, B+B+ at Omega = 2w (off the cut).
Usage: python -B source_m4.py chi Nt ntheta beta_deg lmax
Pair field: G'[X] = -c G''[x,y], c = 1 for identical, 2 for distinct factors (E E = UU + 2 UB + BB).
"""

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
from concurrent.futures import ProcessPoolExecutor
import modes as M
import kerr_np as KN
import parents as PA
import second as SE
import teuk as TK
import radial_m0 as RM

PAIRS = [("U+", "U+", 1.0), ("U+", "B+", 2.0), ("B+", "B+", 1.0)]
_MD = {}


def _mode(chi, w, cU, cB):
    key = (chi, w)
    if key not in _MD:
        md = PA.Mode(chi, w)
        md.cU, md.cB = cU, cB
        _MD[key] = md
    return _MD[key]


def point(args):
    chi, w, cU, cB, r0, th0 = args
    md = _mode(chi, w, cU, cB)
    K = KN.Kerr(chi, r0, th0, 6, height=True)
    Kc = KN.Kerr(chi, r0, th0, 6, conj=True, height=True)
    par = PA.four(md, K, Kc)
    F = {k: SE.Field(K, *par[k]) for k in ("U+", "B+")}
    out = []
    for p, q, c in PAIRS:
        G2 = SE.einstein2(K, F[p], F[q])
        W2, m2 = F[p].W + F[q].W, F[p].m + F[q].m
        T = [[x * (-c / (8 * np.pi)) for x in row] for row in G2]
        T4 = TK.T4_np(K, T, W2, m2)
        out.append((K.Sig * 2 * (K.rho ** -4) * T4).val)
    return out


def run(chi, Nt, nth, beta, lmax, workers=14):
    if chi > 0:
        d = json.load(open("../data/parents_chi0692.json"))["0"]
        w, cU, cB = complex(*d["w"]), complex(*d["cU"]), complex(*d["cB"])
    else:
        w, A0, ls0, b0 = M.qnm(0.0, 2, 2, 0, -2, 0.37 - 0.09j)
        md0 = PA.Mode(0.0, w)
        from t_chi0 import normalize
        normalize(md0, 0.0)
        cU, cB = md0.cU, md0.cB
    W, mm = 2 * w, 4
    x, wq = np.polynomial.legendre.leggauss(nth)
    th = np.arccos(x)
    spher = {l: M.spheroidal(-2, l, mm, chi * W) for l in range(4, lmax + 1)}
    pa = RM.Path(chi, beta, Nt)
    UCUT = 0.08
    near = np.abs(pa.u) < UCUT
    tt = np.linspace(0, 1, 4001)
    Rt = (1 / pa.rp) * (1 - tt) * np.exp(1j * pa.beta * tt)
    ut = (1 - pa.rp * Rt) / (1 - pa.rm * Rt)
    ta = tt[np.argmin(np.abs(np.abs(ut) - UCUT))]
    tb = tt[np.argmin(np.abs(np.abs(ut) - 0.6))]
    naux = 12
    t_aux = ta + (tb - ta) * (1 - np.cos(np.pi * np.arange(naux) / (naux - 1))) / 2
    R_aux = (1 / pa.rp) * (1 - t_aux) * np.exp(1j * pa.beta * t_aux)
    r_nodes = list(pa.r[~near]) + list(1 / R_aux)
    t0 = time.time()
    jobs = [(chi, w, cU, cB, r0, t) for r0 in r_nodes for t in th]
    with ProcessPoolExecutor(workers) as ex:
        vals = list(ex.map(point, jobs, chunksize=4))
    Q = np.array(vals).reshape(len(r_nodes), nth, len(PAIRS))
    nfar = int(np.sum(~near))
    Qfar, Qaux = Q[:nfar], Q[nfar:]
    Phi, lnfac = pa.Phi_and_lnP(W, -2, mm)
    class _P: pass
    aux = _P(); aux.chi, aux.rp, aux.rm, aux.r = chi, pa.rp, pa.rm, 1 / R_aux
    aux.u = (1 - pa.rp * R_aux) / (1 - pa.rm * R_aux)
    Phi_a, lnfac_a = RM.Path.Phi_and_lnP(aux, W, -2, mm)
    res = dict(chi=chi, w=[w.real, w.imag], Nt=Nt, ntheta=nth, beta=beta, pairs={})
    for ip, (p, q, c) in enumerate(PAIRS):
        H = np.zeros(lmax + 1, complex)
        for l in range(4, lmax + 1):
            A, ls, b = spher[l]
            Sl = np.array([M.spheroidal_jet(-2, mm, ls, b, KN.J.Jet.var(t, 1, 1)).val for t in th])
            norm = np.sum(wq * Sl * Sl)
            g = np.zeros(Nt, complex)
            g[~near] = -4 * np.pi * ((Qfar[:, :, ip] * (wq * Sl)).sum(axis=1) / norm) * np.exp(lnfac[~near]) / Phi[~near]
            g_aux = -4 * np.pi * ((Qaux[:, :, ip] * (wq * Sl)).sum(axis=1) / norm) * np.exp(lnfac_a) / Phi_a
            xs = (2 * t_aux - (ta + tb)) / (tb - ta)
            cr = np.polynomial.chebyshev.chebfit(xs, g_aux.real, naux - 3)
            ci = np.polynomial.chebyshev.chebfit(xs, g_aux.imag, naux - 3)
            xn = (2 * pa.t[near] - (ta + tb)) / (tb - ta)
            g[near] = np.polynomial.chebyshev.chebval(xn, cr) + 1j * np.polynomial.chebyshev.chebval(xn, ci)
            cs = M.leaver_c(W, chi, -2, mm, A)
            f, f1, f0 = pa.solve(cs, g)
            for L, bL in zip(ls, b):
                if L <= lmax:
                    H[int(L)] += f1 / (4 * W * W) * bL
        res["pairs"][p + q] = [[H[L].real, H[L].imag] for L in range(lmax + 1)]
    print("done in %.0fs" % (time.time() - t0), flush=True)
    return res


if __name__ == "__main__":
    chi, Nt, nth, beta, lmax = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
    res = run(chi, Nt, nth, beta, lmax)
    json.dump(res, open("../data/m4_chi%.6f_N%d_b%d.json" % (chi, Nt, int(round(beta))), "w"), indent=1)
    tot = 0
    for p, q, c in PAIRS:
        H = np.array(res["pairs"][p + q]); H = H[:, 0] + 1j * H[:, 1]
        tot = tot + H
        print("%s%s  (4,4) %s  (5,4) %s  (6,4) %s" % (p, q, np.round(H[4], 10), np.round(H[5], 10), np.round(H[6], 10)))
    print("total (4,4) %s   [chi=0 reference 0.153122626963-0.010443911002i]" % np.round(tot[4], 10))
