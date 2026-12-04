"Independent psi4 route (scoping source_m4.py logic): sourced radial Teukolsky solve for the m = 4 pairs, unit pair\nnormalization T = -G''[x,y]/(8 pi) for all three pairs (so it maps onto the 2D h~_xy), saving the radial functions\nf_l(t) = <rho^-4 psi4, S_l>/<S_l,S_l> * exp(iWh)/P at the path nodes (and the strains)."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import jets as J
import modes as M
import kerr_np as KN
import second as SE
import teuk as TK
import radial_m0 as RM
import metric2d as MD
import m4lib as L


def point(args):
    chi, r0, th0 = args
    md = MD.get_mode(chi, 0)
    K = KN.Kerr(chi, r0, th0, 6, height=True)
    Kc = KN.Kerr(chi, r0, th0, 6, conj=True, height=True)
    par = L.plus_parents(md, K, Kc)
    F = {k: SE.Field(K, *par[k]) for k in ("U+", "B+")}
    out = []
    for p, q in L.PAIRS:
        G2 = SE.einstein2(K, F[p], F[q])
        W2, m2 = F[p].W + F[q].W, F[p].m + F[q].m
        T = [[x * (-1.0 / (8 * np.pi)) for x in row] for row in G2]
        T4 = TK.T4_np(K, T, W2, m2)
        out.append((K.Sig * 2 * (K.rho ** -4) * T4).val)
    return out


def run(chi, beta, Nt, nth, lmax, workers=8):
    md = MD.get_mode(chi, 0)
    W, mm = 2 * md.w, 4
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
    jobs = [(chi, r0, t_) for r0 in r_nodes for t_ in th]
    with ProcessPoolExecutor(L.nworkers(workers)) as ex:
        vals = list(ex.map(point, jobs, chunksize=2))
    Q = np.array(vals).reshape(len(r_nodes), nth, 3)
    nfar = int(np.sum(~near))
    Qfar, Qaux = Q[:nfar], Q[nfar:]
    Phi, lnfac = pa.Phi_and_lnP(W, -2, mm)

    class _P:
        pass
    aux = _P(); aux.chi, aux.rp, aux.rm, aux.r = chi, pa.rp, pa.rm, 1 / R_aux
    aux.u = (1 - pa.rp * R_aux) / (1 - pa.rm * R_aux)
    Phi_a, lnfac_a = RM.Path.Phi_and_lnP(aux, W, -2, mm)
    H = np.zeros((3, lmax + 1), complex)
    fsave = {}
    for ip in range(3):
        for l in range(4, lmax + 1):
            A, ls, b = spher[l]
            Sl = np.array([M.spheroidal_jet(-2, mm, ls, b, J.Jet.var(t_, 1, 1)).val for t_ in th])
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
            fsave["f_%d_%d" % (ip, l)] = f
            fsave["f1_%d_%d" % (ip, l)] = f1
            for Lq, bL in zip(ls, b):
                if Lq <= lmax:
                    H[ip, int(Lq)] += f1 / (4 * W * W) * bL
    out = L.DATA / ("teuk1d_chi%.4f_b%d_N%d.npz" % (chi, int(beta), Nt))
    np.savez(out, t=pa.t, r=pa.r, x=pa.x, wb=pa.wb, near=near, H=H, beta=beta, lmax=lmax, **fsave)
    print("chi=%g beta=%g Nt=%d nth=%d: %.0fs" % (chi, beta, Nt, nth, time.time() - t0))
    for ip, nm in enumerate(["UU", "UB", "BB"]):
        print("  %s (4,4) %.10f%+.10fi  (5,4) %.4e%+.4ei  (6,4) %.4e%+.4ei" % (nm, H[ip, 4].real, H[ip, 4].imag,
              H[ip, 5].real, H[ip, 5].imag, H[ip, 6].real, H[ip, 6].imag), flush=True)


if __name__ == "__main__":
    chi, beta, Nt, nth, lmax = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    workers = int(sys.argv[6]) if len(sys.argv) > 6 else 8
    run(chi, beta, Nt, nth, lmax, workers)
