"1D second-order psi4 radial functions (unit pair normalization G'[h~] = -G''[x,y]) per spheroidal l:\n(a) on a lip contour (outgoing condition) -> horizon value f_l(0);  (b) on a target contour with f_l(0) imposed (LS).\nrho^-4 psi4 = sum_l P(r) f_l(r) S_l(theta)  (scoping normalization).   Usage:\n  python -B weyl1d.py chi n3 beta_target Nt_target Nt_lip nth lmax [lips]\nSaves data/w1d_<tag>.npz with f at target nodes for every (pair, lip, l)."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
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
import second as SE
import teuk as TK
import radial_m0 as RM
import metric2d as MD

PAIRS = [("B+", "U-"), ("U+", "B-"), ("U+", "U-"), ("B+", "B-")]


def point(args):
    chi, na, nb, r0, th0 = args
    K = KN.Kerr(chi, r0, th0, 6, height=True)
    Kc = KN.Kerr(chi, r0, th0, 6, conj=True, height=True)
    pa_ = PA.four(MD.get_mode(chi, na), K, Kc)
    pb_ = PA.four(MD.get_mode(chi, nb), K, Kc) if nb != na else pa_
    par = {"U+": pa_["U+"], "B+": pa_["B+"], "U-": pb_["U-"], "B-": pb_["B-"]}
    F = {k: SE.Field(K, *v) for k, v in par.items()}
    out = []
    for p, q in PAIRS:
        G2 = SE.einstein2(K, F[p], F[q])
        W2, m2 = F[p].W + F[q].W, F[p].m + F[q].m
        T = [[x * (-1.0 / (8 * np.pi)) for x in row] for row in G2]
        out.append((K.Sig * 2 * (K.rho ** -4) * TK.T4_np(K, T, W2, m2)).val)
    return out


def radial_sources(chi, na, nb, beta, Nt, nth, lmax, workers=int(os.environ.get('MIXED_WORKERS', '8'))):
    """g[pair, l, node] on Path(chi, beta, Nt) with scoping's near-horizon polynomial treatment."""
    md0, md3 = MD.get_mode(chi, na), MD.get_mode(chi, nb)
    W = md0.w - np.conj(md3.w)
    x, wq = np.polynomial.legendre.leggauss(nth)
    th = np.arccos(x)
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
    jobs = [(chi, na, nb, r0, t_) for r0 in r_nodes for t_ in th]
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with ProcessPoolExecutor(workers, mp_context=__import__('multiprocessing').get_context('spawn')) as ex:  # spawn on every OS (Linux fork would inherit the parent's BLAS threads)
        vals = list(ex.map(point, jobs, chunksize=4))
    Q = np.array(vals).reshape(len(r_nodes), nth, len(PAIRS))
    nfar = int(np.sum(~near))
    Qfar, Qaux = Q[:nfar], Q[nfar:]
    Phi, lnfac = pa.Phi_and_lnP(W, -2, 0)
    class _P: pass
    aux = _P(); aux.chi, aux.rp, aux.rm, aux.r = chi, pa.rp, pa.rm, 1 / R_aux
    aux.u = (1 - pa.rp * R_aux) / (1 - pa.rm * R_aux)
    Phi_a, lnfac_a = RM.Path.Phi_and_lnP(aux, W, -2, 0)
    spher = {l: M.spheroidal(-2, l, 0, chi * W) for l in range(2, lmax + 1)}
    g = np.zeros((len(PAIRS), lmax + 1, Nt), complex)
    for l in range(2, lmax + 1):
        A, ls, b = spher[l]
        Sl = np.array([M.spheroidal_jet(-2, 0, ls, b, J.Jet.var(t_, 1, 1)).val for t_ in th])
        norm = np.sum(wq * Sl * Sl)
        for ip in range(len(PAIRS)):
            g[ip, l, ~near] = -4 * np.pi * ((Qfar[:, :, ip] * (wq * Sl)).sum(axis=1) / norm) * np.exp(lnfac[~near]) / Phi[~near]
            ga = -4 * np.pi * ((Qaux[:, :, ip] * (wq * Sl)).sum(axis=1) / norm) * np.exp(lnfac_a) / Phi_a
            xs = (2 * t_aux - (ta + tb)) / (tb - ta)
            cr = np.polynomial.chebyshev.chebfit(xs, ga.real, naux - 3)
            ci = np.polynomial.chebyshev.chebfit(xs, ga.imag, naux - 3)
            xn = (2 * pa.t[near] - (ta + tb)) / (tb - ta)
            g[ip, l, near] = np.polynomial.chebyshev.chebval(xn, cr) + 1j * np.polynomial.chebyshev.chebval(xn, ci)
    return pa, W, spher, g


def bary_row(x, wb, x0):
    d = x0 - x
    q = wb / d
    return q / np.sum(q)


def main():
    chi = float(sys.argv[1])
    bts = [float(v) for v in sys.argv[3].split(",")]
    na, nb = [int(v) for v in sys.argv[2].split(",")]
    Ntt, Ntl, nth, lmax = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7])
    lips = [float(v) for v in sys.argv[8].split(",")] if len(sys.argv) > 8 else [88.0, -88.0]
    t0 = time.time()
    f0 = {}
    f1 = {}
    src = os.environ.get("MIXED_LIPS_FROM", "")
    if src:
        w = np.load(MD.DATA / ("w1d_%s.npz" % src))
        for L in lips:
            for l in range(2, lmax + 1):
                for ip in range(len(PAIRS)):
                    f0[(ip, L, l)] = complex(w["f0_%d_%g_%d" % (ip, L, l)])
                    f1[(ip, L, l)] = complex(w["f1_%d_%g_%d" % (ip, L, l)])
        print("lip data reused from", src, flush=True)
        lips_to_solve = []
    else:
        lips_to_solve = lips
    for L in lips_to_solve:
        pa, W, spher, g = radial_sources(chi, na, nb, L, Ntl, nth + 4, lmax)
        for l in range(2, lmax + 1):
            cs = M.leaver_c(W, chi, -2, 0, spher[l][0])
            for ip in range(len(PAIRS)):
                f, fs, fh = pa.solve(cs, g[ip, l])
                f0[(ip, L, l)], f1[(ip, L, l)] = fh, fs
        print("lip %g done %.0fs" % (L, time.time() - t0), flush=True)
    for bt in bts:
        target(chi, na, nb, bt, Ntt, Ntl, nth, lmax, lips, f0, f1, t0)


def target(chi, na, nb, bt, Ntt, Ntl, nth, lmax, lips, f0, f1, t0):
    pa, W, spher, g = radial_sources(chi, na, nb, bt, Ntt, nth + 4, lmax)
    match = os.environ.get("MIXED_MATCH", "horizon")
    row0 = bary_row(pa.x, pa.wb, -1.0) if match == "horizon" else bary_row(pa.x, pa.wb, 1.0)
    fval = f0 if match == "horizon" else f1
    out = {"g_%d_%d" % (ip, l): g[ip, l] for ip in range(len(PAIRS)) for l in range(2, lmax + 1)}
    for l in range(2, lmax + 1):
        cs = M.leaver_c(W, chi, -2, 0, spher[l][0])
        A = pa.operator(cs)
        sc = np.linalg.norm(A, axis=1)
        for ip in range(len(PAIRS)):
            for L in lips:
                Aa = np.vstack([A / sc[:, None], row0[None, :] * 10.0])
                bb = np.concatenate([g[ip, l] / sc, [fval[(ip, L, l)] * 10.0]])
                f, *_ = np.linalg.lstsq(Aa, bb, rcond=None)
                out["f_%d_%g_%d" % (ip, L, l)] = f
                out["res_%d_%g_%d" % (ip, L, l)] = np.linalg.norm(Aa @ f - bb) / np.linalg.norm(bb)
    tag = "chi%.4f_n%d%d_bt%d_Nt%d_Nl%d%s" % (chi, na, nb, int(bt), Ntt, Ntl, "" if match == "horizon" else "_scri")
    np.savez(MD.DATA / ("w1d_%s.npz" % tag), x=pa.x, wb=pa.wb, beta=bt, Nt=Ntt, lmax=lmax, lips=np.array(lips),
             W=W, **out, **{"f0_%d_%g_%d" % k: v for k, v in f0.items()}, **{"f1_%d_%g_%d" % k: v for k, v in f1.items()})
    for ip, (p, q) in enumerate(PAIRS):
        print("%s%s L=2 strains (lips, from f1 b/(4W^2) of l=2 only): " % (p, q) +
              "  ".join("%g: %s" % (L, np.round(f1[(ip, L, 2)] / (4 * W * W), 9)) for L in lips))
    print("saved", tag, "%.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
