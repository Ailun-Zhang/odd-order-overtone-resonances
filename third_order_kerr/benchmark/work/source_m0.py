"""Second-order m=0 Teukolsky source of the helicity pairs at Omega2 = w - conj(w), its spheroidal projection,
the radial solve on both lips and the (L,0) strains.   Usage: python -B source_m0.py chi Nt [ntheta]

Pair field X_xy solves G'[X] = -2 G''[x,y]  =>  T = -2 G''/(8 pi);  master: T(rho^-4 psi4) = 4 pi Sigma 2 rho^-4 T4;
L_r R_l = -4 pi <Sigma 2 rho^-4 T4, S_l>/<S_l,S_l>;  R_l -> (r/2)^3 e^{i W r*} f_l(1);  H = (2/W^2) r psi4.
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

PAIRS = [("B+", "U-"), ("U+", "B-"), ("U+", "U-"), ("B+", "B-")]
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
    F = {k: SE.Field(K, *v) for k, v in par.items()}
    out = []
    for p, q in PAIRS:
        G2 = SE.einstein2(K, F[p], F[q])
        W2, m2 = F[p].W + F[q].W, F[p].m + F[q].m
        T = [[x * (-2.0 / (8 * np.pi)) for x in row] for row in G2]
        T4 = TK.T4_np(K, T, W2, m2)
        out.append((K.Sig * 2 * (K.rho ** -4) * T4).val)
    return out


def run(chi, Nt, nth, betas=(88.0, -88.0), lmax=6, workers=14):
    pars = json.load(open("../data/parents_chi0692.json")) if chi > 0 else None
    if chi > 0:
        d = pars["0"]
        w, cU, cB = complex(*d["w"]), complex(*d["cU"]), complex(*d["cB"])
    else:
        w, A0, ls0, b0 = M.qnm(0.0, 2, 2, 0, -2, 0.37 - 0.09j)
        md0 = PA.Mode(0.0, w)
        from t_chi0 import normalize
        normalize(md0, 0.0)
        cU, cB = md0.cU, md0.cB
    W = w - np.conj(w)
    x, wq = np.polynomial.legendre.leggauss(nth)
    th = np.arccos(x)
    res = dict(chi=chi, w=[w.real, w.imag], Omega2=[W.real, W.imag], Nt=Nt, ntheta=nth, lips={})
    spher = {}
    for l in range(2, lmax + 1):
        A, ls, b = M.spheroidal(-2, l, 0, chi * W)
        spher[l] = (A, ls, b)
    for beta in betas:
        t0 = time.time()
        pa = RM.Path(chi, beta, Nt)
        # near-horizon nodes (|u| < UCUT) lose precision in BL/Kinnersley form: replace their source values by a
        # polynomial in t fitted to auxiliary points on the same path with |u| in [UCUT, 0.6] (g is analytic in |u|<1)
        UCUT = 0.08
        near = np.abs(pa.u) < UCUT
        tt = np.linspace(0, 1, 4001)
        aux_path = RM.Path(chi, beta, Nt)
        Rt = (1 / pa.rp) * (1 - tt) * np.exp(1j * pa.beta * tt)
        ut = (1 - pa.rp * Rt) / (1 - pa.rm * Rt)
        ta = tt[np.argmin(np.abs(np.abs(ut) - UCUT))]
        tb = tt[np.argmin(np.abs(np.abs(ut) - 0.6))]
        naux = 12
        t_aux = ta + (tb - ta) * (1 - np.cos(np.pi * np.arange(naux) / (naux - 1))) / 2
        R_aux = (1 / pa.rp) * (1 - t_aux) * np.exp(1j * pa.beta * t_aux)
        r_aux = 1 / R_aux
        r_nodes = list(pa.r[~near]) + list(r_aux)
        jobs = [(chi, w, cU, cB, r0, t) for r0 in r_nodes for t in th]
        with ProcessPoolExecutor(workers) as ex:
            vals = list(ex.map(point, jobs, chunksize=4))
        Qall = np.array(vals).reshape(len(r_nodes), nth, len(PAIRS))
        nfar = int(np.sum(~near))
        Qfar, Qaux = Qall[:nfar], Qall[nfar:]
        Phi, lnfac = pa.Phi_and_lnP(W, -2, 0)
        # auxiliary-point Phi and log factor
        class _P: pass
        aux = _P(); aux.chi, aux.rp, aux.rm, aux.r = chi, pa.rp, pa.rm, r_aux
        aux.u = (1 - pa.rp * R_aux) / (1 - pa.rm * R_aux)
        Phi_a, lnfac_a = RM.Path.Phi_and_lnP(aux, W, -2, 0)
        lipres = {}
        for ip, (p, q) in enumerate(PAIRS):
            H = np.zeros(lmax + 1, complex)
            fl1 = {}
            for l in range(2, lmax + 1):
                A, ls, b = spher[l]
                Sl = np.array([M.spheroidal_jet(-2, 0, ls, b, KN.J.Jet.var(t, 1, 1)).val for t in th])
                norm = np.sum(wq * Sl * Sl)
                g = np.zeros(Nt, complex)
                Tl_far = (Qfar[:, :, ip] * (wq * Sl)).sum(axis=1) / norm
                g[~near] = -4 * np.pi * Tl_far * np.exp(lnfac[~near]) / Phi[~near]
                Tl_aux = (Qaux[:, :, ip] * (wq * Sl)).sum(axis=1) / norm
                g_aux = -4 * np.pi * Tl_aux * np.exp(lnfac_a) / Phi_a
                if np.any(near):
                    xs = (2 * t_aux - (ta + tb)) / (tb - ta)
                    cr = np.polynomial.chebyshev.chebfit(xs, g_aux.real, naux - 3)
                    ci = np.polynomial.chebyshev.chebfit(xs, g_aux.imag, naux - 3)
                    xn = (2 * pa.t[near] - (ta + tb)) / (tb - ta)
                    g[near] = np.polynomial.chebyshev.chebval(xn, cr) + 1j * np.polynomial.chebyshev.chebval(xn, ci)
                cs = M.leaver_c(W, chi, -2, 0, A)
                f, f1, f0 = pa.solve(cs, g)
                fl1[l] = f1
                for L, bL in zip(ls, b):
                    if L <= lmax:
                        H[int(L)] += f1 / (4 * W * W) * bL
            lipres[p + q] = dict(H=[[H[L].real, H[L].imag] for L in range(lmax + 1)],
                                 f1={str(l): [v.real, v.imag] for l, v in fl1.items()})
        res["lips"][str(beta)] = lipres
        print("beta=%5.1f done in %.0fs" % (beta, time.time() - t0), flush=True)
    return res


if __name__ == "__main__":
    chi = float(sys.argv[1])
    Nt = int(sys.argv[2])
    nth = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    lmax = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    res = run(chi, Nt, nth, lmax=lmax)
    fn = "../data/m0_chi%.6f_N%d_th%d.json" % (chi, Nt, nth)
    json.dump(res, open(fn, "w"), indent=1)
    for p, q in PAIRS:
        tag = p + q
        a = np.array(res["lips"]["88.0"][tag]["H"])
        b = np.array(res["lips"]["-88.0"][tag]["H"])
        Ha, Hb = a[:, 0] + 1j * a[:, 1], b[:, 0] + 1j * b[:, 1]
        for L in (2, 3, 4):
            print("%s L=%d  +88: %s   -88: %s   mean: %s" % (tag, L, np.round(Ha[L], 9), np.round(Hb[L], 9), np.round((Ha[L] + Hb[L]) / 2, 9)))
