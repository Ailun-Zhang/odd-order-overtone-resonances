"""Cubic response to the analytic m=0 lip difference Delta h2 = h2(+88) - h2(-88) (lipdiff.py), per channel:
S_D(x1,x2,x3) = -2 (G''[x1, D(x2,x3)] + G''[x2, D(x1,x3)])   (G''' and the m=4 exchange do not depend on the lip).
z_+ = z_- + z_D,  z_mean = z_- + z_D/2.   Same contour, nodes and near-horizon fill as third.py.
Usage: python -B third_delta.py chi beta Nt3 nth3 lmax3 w1d_tag lmax2"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
import sys
import json
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import jets as J
import modes as M
if __import__('os').environ.get('MIXED_SPEEDUPS', '0') == '1':
    import jet_acceleration  # noqa: F401  (benchmark: exact caching/vectorization of swsh_jet, radial_jet)
import kerr_np as KN
import parents as PA
import teuk as TK
import metric2d as MD
import radial_m0 as RM
import lipdiff as LD
import tensor_vertex as T3
import third as TH

_LM = {}


def get_lm(path):
    if path not in _LM:
        d = np.load(path, allow_pickle=True)
        chi, W, beta = float(d["chi"]), complex(d["W"]), float(d["beta"])
        ls = [int(x) for x in d["ls"]]
        LM = LD.LipModes.__new__(LD.LipModes)
        LM.chi, LM.W, LM.beta, LM.ls = chi, W, beta, ls
        LM.t_nodes = d["t_nodes"]
        LM.rad, LM.ang, LM.data = {}, {}, {}
        for l in ls:
            Ap, lsp, bp = M.spheroidal(2, l, 0, chi * W)
            Am, lsm, bm = M.spheroidal(-2, l, 0, chi * W)
            LM.ang[l] = (lsp, bp, lsm, bm)
            LM.rad[l] = (LD.RadialIn(chi, W, 2, 0, Ap, beta, nterms=10), None)
            LM.data[l] = d["f_%d" % l]
        LM.K4 = {l: complex(d["K4_%d" % l]) for l in ls}
        LM.K4b = {l: complex(d["K4b_%d" % l]) for l in ls}
        al = {ip: {l: complex(d["al_%d_%d" % (ip, l)]) for l in ls} for ip in range(4)}
        _LM[path] = (LM, al)
    return _LM[path]


def node(args):
    chi, r0, th0, t0, path = args
    N = 6
    LM, al = get_lm(path)
    md0 = MD.get_mode(chi, 0)
    K = KN.Kerr(chi, r0, th0, N, height=True)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=True)
    par = PA.four(md0, K, Kc)
    D = LD.delta_fields(LM, al, r0, th0, N, t0)
    Dh = {}
    for ip, (p, q) in enumerate(LD.PAIRS):
        Dh[(p, q)] = Dh[(q, p)] = (D[ip], LM.W, 0)
    out = []
    for (x1, x2, x3) in TH.CHANNELS:
        a, b, c = par[x1], par[x2], par[x3]
        W3, m3 = a[1] + b[1] + c[1], a[2] + b[2] + c[2]
        G1 = T3.einstein2(K, a, Dh[(x2, x3)], n=2)
        G2 = T3.einstein2(K, b, Dh[(x1, x3)], n=2)
        S = [[(G1[i][j] + G2[i][j]) * (-2.0 / (8 * np.pi)) for j in range(4)] for i in range(4)]
        out.append((K.Sig * 2 * (K.rho ** -4) * TK.T4_np(K, S, W3, m3)).val)
    return out


def main():
    chi, beta, Nt3, nth3, lmax = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    w1dtag, lmax2 = sys.argv[6], int(sys.argv[7])
    md0 = MD.get_mode(chi, 0)
    W2 = md0.w - np.conj(md0.w)
    W3, m3 = 2 * md0.w - np.conj(md0.w), 2
    UCUT = float(os.environ.get("MIXED_UCUT", "0.2")); ULO = float(os.environ.get("MIXED_ULO", str(UCUT)))
    UHI = float(os.environ.get("MIXED_UHI", "0.7")); naux = int(os.environ.get("MIXED_NAUX", "14"))
    ndeg = int(os.environ.get("MIXED_DEG", str(naux - 4)))
    x, wq = np.polynomial.legendre.leggauss(nth3)
    th = np.arccos(x)
    pa = RM.Path(chi, beta, Nt3)
    near = np.abs(pa.u) < UCUT
    tt = np.linspace(0, 1, 4001)
    Rt = (1 / pa.rp) * (1 - tt) * np.exp(1j * pa.beta * tt)
    ut = (1 - pa.rp * Rt) / (1 - pa.rm * Rt)
    ta = tt[np.argmin(np.abs(np.abs(ut) - ULO))]
    tb = tt[np.argmin(np.abs(np.abs(ut) - UHI))]
    t_aux = ta + (tb - ta) * (1 - np.cos(np.pi * np.arange(naux) / (naux - 1))) / 2
    R_aux = (1 / pa.rp) * (1 - t_aux) * np.exp(1j * pa.beta * t_aux)
    t_nodes = np.concatenate([pa.t[~near], t_aux])
    r_nodes = np.concatenate([pa.r[~near], 1 / R_aux])
    # lip modes precomputed at all nodes
    t0 = time.time()
    LM = LD.LipModes(chi, W2, beta, lmax2, t_nodes)
    LM.normalize()
    w1d = np.load(MD.DATA / ("w1d_%s.npz" % w1dtag))
    if os.environ.get("MIXED_ALPHA", "horizon") == "scri":
        al, fin = LD.alphas_scri(w1d, lmax2, chi, W2, beta)
        print("alpha from scri amplitudes; f_in(scri):", {l: np.round(v, 4) for l, v in fin.items()}, flush=True)
    else:
        al = LD.alphas(w1d, lmax2)
    path = str(MD.DATA / ("lipmodes_%s_N%d.npz" % (w1dtag, Nt3)))
    save = dict(chi=chi, W=W2, beta=beta, ls=np.array(LM.ls), t_nodes=LM.t_nodes)
    for l in LM.ls:
        save["f_%d" % l] = LM.data[l]; save["K4_%d" % l] = LM.K4[l]; save["K4b_%d" % l] = LM.K4b[l]
        for ip in range(4):
            save["al_%d_%d" % (ip, l)] = al[ip][l]
    np.savez(path, **save)
    print("lip modes ready %.0fs" % (time.time() - t0), flush=True)
    jobs = [(chi, r0, t_, tn, path) for r0, tn in zip(r_nodes, t_nodes) for t_ in th]
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with ProcessPoolExecutor(int(os.environ.get('MIXED_WORKERS', '7')), mp_context=__import__('multiprocessing').get_context('spawn')) as ex:  # spawn on every OS
        vals = list(ex.map(node, jobs, chunksize=1))
    Q = np.array(vals).reshape(len(r_nodes), nth3, len(TH.CHANNELS))
    nfar = int(np.sum(~near))
    Qfar, Qaux = Q[:nfar], Q[nfar:]
    Phi, lnfac = pa.Phi_and_lnP(W3, -2, m3)
    class _P: pass
    aux = _P(); aux.chi, aux.rp, aux.rm, aux.r = chi, pa.rp, pa.rm, 1 / R_aux
    aux.u = (1 - pa.rp * R_aux) / (1 - pa.rm * R_aux)
    Phi_a, lnfac_a = RM.Path.Phi_and_lnP(aux, W3, -2, m3)
    spher = {l: M.spheroidal(-2, l, m3, chi * W3) for l in range(2, lmax + 1)}
    res = dict(chi=chi, beta=beta, Nt3=Nt3, nth3=nth3, w1d=w1dtag, lmax2=lmax2, channels={},
               fill=dict(UCUT=UCUT, ULO=ULO, UHI=UHI, naux=naux, ndeg=ndeg))
    for ic, ch in enumerate(TH.CHANNELS):
        H = np.zeros(lmax + 1, complex)
        for l in range(2, lmax + 1):
            A, ls, b = spher[l]
            Sl = np.array([M.spheroidal_jet(-2, m3, ls, b, J.Jet.var(t_, 1, 1)).val for t_ in th])
            norm = np.sum(wq * Sl * Sl)
            g = np.zeros(Nt3, complex)
            g[~near] = -4 * np.pi * ((Qfar[:, :, ic] * (wq * Sl)).sum(axis=1) / norm) * np.exp(lnfac[~near]) / Phi[~near]
            ga = -4 * np.pi * ((Qaux[:, :, ic] * (wq * Sl)).sum(axis=1) / norm) * np.exp(lnfac_a) / Phi_a
            xs = (2 * t_aux - (ta + tb)) / (tb - ta)
            cr = np.polynomial.chebyshev.chebfit(xs, ga.real, ndeg); ci = np.polynomial.chebyshev.chebfit(xs, ga.imag, ndeg)
            xn = (2 * pa.t[near] - (ta + tb)) / (tb - ta)
            g[near] = np.polynomial.chebyshev.chebval(xn, cr) + 1j * np.polynomial.chebyshev.chebval(xn, ci)
            f, f1, f0 = pa.solve(M.leaver_c(W3, chi, -2, m3, A), g)
            for L, bL in zip(ls, b):
                if L <= lmax:
                    H[int(L)] += f1 / (4 * W3 * W3) * bL
        res["channels"]["".join(c[0] for c in ch)] = [[H[L].real, H[L].imag] for L in range(lmax + 1)]
    out = MD.DATA / ("thirdD_chi%.4f_b%d_N%d_th%d_%s_%s.json" % (chi, int(beta), Nt3, nth3, w1dtag, os.environ.get("MIXED_DMODE", "both") + ("_ascri" if os.environ.get("MIXED_ALPHA", "horizon") == "scri" else "")))
    json.dump(res, open(out, "w"), indent=1)
    for k, v in res["channels"].items():
        Hh = np.array(v); print("%s  z_D (2,2) %s" % (k, np.round(Hh[2, 0] + 1j * Hh[2, 1], 10)))
    print("done %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
