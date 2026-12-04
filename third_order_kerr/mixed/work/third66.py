"Same-sign cubic check: E^3 -> (6,6) at 3 w0 (Chen-Xie / radial: 0.04034431403-0.00653401298i at chi=0).\nS = -2 G''[E, h_EE] - G'''[E,E,E] with h_EE = sum over ordered (x,y) of h~_xy, E = U+ + B+. Parts reported separately."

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
import kerr_np as KN
import parents as PA
import teuk as TK
import cubic as CU
import metric2d as MD
import radial_m0 as RM
import third as TH


def node(args):
    chi, r0, th0, tag4, beta = args
    N = 6
    md0 = MD.get_mode(chi, 0)
    K = KN.Kerr(chi, r0, th0, N, height=True)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=True)
    p0 = PA.four(md0, K, Kc)
    hE = [[p0["U+"][0][a][b] + p0["B+"][0][a][b] for b in range(4)] for a in range(4)]
    E = CU.F(K, hE, md0.w, 2)
    bs4, X4, m4 = TH.load2(chi, beta, "m4", tag4, 0)
    hEE = None
    for ip, (p, q) in enumerate(m4["pairs"]):
        Kh, hj = MD.field_jets(bs4, X4[:, ip], r0, th0, N)
        mult = 1.0 if p == q else 2.0
        hEE = [[x * mult for x in row] for row in hj] if hEE is None else [[hEE[a][b] + hj[a][b] * mult for b in range(4)] for a in range(4)]
    H2 = CU.F(K, hEE, bs4.W, bs4.m)
    W3, m3 = 3 * md0.w, 6
    S3 = CU.einstein3(K, E, E, E)
    S2 = CU.einstein2(K, E, H2, vac=(True, False))
    out = []
    for T in ([[-x for x in row] for row in S3], [[-2 * x for x in row] for row in S2]):
        T = [[x * (1.0 / (8 * np.pi)) for x in row] for row in T]
        out.append((K.Sig * 2 * (K.rho ** -4) * TK.T4_np(K, T, W3, m3)).val)
    return out


def main():
    chi, beta, Nt3, nth3, tag4 = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    md0 = MD.get_mode(chi, 0)
    W3, m3 = 3 * md0.w, 6
    x, wq = np.polynomial.legendre.leggauss(nth3)
    th = np.arccos(x)
    pa = RM.Path(chi, beta, Nt3)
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
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with ProcessPoolExecutor(int(os.environ.get('MIXED_WORKERS', '8'))) as ex:
        vals = list(ex.map(node, [(chi, r0, t_, tag4, beta) for r0 in r_nodes for t_ in th], chunksize=1))
    Q = np.array(vals).reshape(len(r_nodes), nth3, 2)
    nfar = int(np.sum(~near))
    Phi, lnfac = pa.Phi_and_lnP(W3, -2, m3)
    class _P: pass
    aux = _P(); aux.chi, aux.rp, aux.rm, aux.r = chi, pa.rp, pa.rm, 1 / R_aux
    aux.u = (1 - pa.rp * R_aux) / (1 - pa.rm * R_aux)
    Phi_a, lnfac_a = RM.Path.Phi_and_lnP(aux, W3, -2, m3)
    tot = 0
    for ic, name in enumerate(["G3", "G2xh2"]):
        H = 0
        for l in range(6, 10):
            A, ls, b = M.spheroidal(-2, l, m3, chi * W3)
            Sl = np.array([M.spheroidal_jet(-2, m3, ls, b, J.Jet.var(t_, 1, 1)).val for t_ in th])
            norm = np.sum(wq * Sl * Sl)
            g = np.zeros(Nt3, complex)
            g[~near] = -4 * np.pi * ((Q[:nfar, :, ic] * (wq * Sl)).sum(axis=1) / norm) * np.exp(lnfac[~near]) / Phi[~near]
            ga = -4 * np.pi * ((Q[nfar:, :, ic] * (wq * Sl)).sum(axis=1) / norm) * np.exp(lnfac_a) / Phi_a
            xs = (2 * t_aux - (ta + tb)) / (tb - ta)
            cr = np.polynomial.chebyshev.chebfit(xs, ga.real, naux - 3); ci = np.polynomial.chebyshev.chebfit(xs, ga.imag, naux - 3)
            xn = (2 * pa.t[near] - (ta + tb)) / (tb - ta)
            g[near] = np.polynomial.chebyshev.chebval(xn, cr) + 1j * np.polynomial.chebyshev.chebval(xn, ci)
            f, f1, f0 = pa.solve(M.leaver_c(W3, chi, -2, m3, A), g)
            for L, bL in zip(ls, b):
                if L == 6:
                    H += f1 / (4 * W3 * W3) * bL
        tot += H
        print("%s (6,6) %s" % (name, np.round(H, 10)))
    print("total (6,6) %s   [chi=0 ref 0.04034431403-0.00653401298i]  %.0fs" % (np.round(tot, 10), time.time() - t0))


if __name__ == "__main__":
    main()
