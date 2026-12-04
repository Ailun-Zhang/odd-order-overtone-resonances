"""Contour moments of the cubic response at fixed factored source. Requires the neutral and fourth-harmonic metric arrays."""
import os
import sys
import json
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import jets as J
import modes as M
if os.environ.get('MIXED_SPEEDUPS', '0') == '1':
    import jet_acceleration  # noqa: F401
import metric2d as MD
import radial_m0 as RM
import third as TH

KEYS = ["".join(c[0] for c in ch) for ch in TH.CHANNELS]
MULT = np.array([2 if k[0] != k[1] else 1 for k in KEYS])
RULEA = np.array([k in ("BBU", "UBU") for k in KEYS])


def geometry(chi, beta, Nt3):
    pa = RM.Path(chi, beta, Nt3)
    UCUT = float(os.environ.get("MIXED_UCUT", "0.08")); ULO = float(os.environ.get("MIXED_ULO", str(UCUT)))
    UHI = float(os.environ.get("MIXED_UHI", "0.6"))
    naux = int(os.environ.get("MIXED_NAUX", "12")); ndeg = int(os.environ.get("MIXED_DEG", str(naux - 3)))
    near = np.abs(pa.u) < UCUT
    tt = np.linspace(0, 1, 4001)
    Rt = (1 / pa.rp) * (1 - tt) * np.exp(1j * pa.beta * tt)
    ut = (1 - pa.rp * Rt) / (1 - pa.rm * Rt)
    ta = tt[np.argmin(np.abs(np.abs(ut) - ULO))]
    tb = tt[np.argmin(np.abs(np.abs(ut) - UHI))]
    t_aux = ta + (tb - ta) * (1 - np.cos(np.pi * np.arange(naux) / (naux - 1))) / 2
    R_aux = (1 / pa.rp) * (1 - t_aux) * np.exp(1j * pa.beta * t_aux)
    r_nodes = list(pa.r[~near]) + list(1 / R_aux)
    fill = dict(UCUT=UCUT, ULO=ULO, UHI=UHI, naux=naux, ndeg=ndeg)
    return pa, near, ta, tb, t_aux, R_aux, r_nodes, fill


def node_values(chi, beta, Nt3, nth3, tag0, tag4, r_nodes, th, cache):
    if os.path.exists(cache):
        return np.load(cache)["Q"], 0.0
    jobs = [(chi, 0, r0, t_, tag0, tag4, beta) for r0 in r_nodes for t_ in th]
    t0 = time.time()
    os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with ProcessPoolExecutor(int(os.environ.get('MIXED_WORKERS', '1')), mp_context=__import__('multiprocessing').get_context('spawn')) as ex:
        vals = list(ex.map(TH.node, jobs, chunksize=1))
    Q = np.array(vals).reshape(len(r_nodes), nth3, len(TH.CHANNELS))
    np.savez(cache, Q=Q)
    return Q, time.time() - t0


def sources(chi, W3, m3, geo, Q, th, wq, lmax, wsrc=None):
    """g_l (channels x Nt3) at W3 exactly as third.py, with the spheroidal data at chi W3.
    wsrc: 'fixed-T' continuation, the factored source of the same T(r) for the Leaver form at w = wsrc:
    g = T/(Phi P_w) = projQ exp(lnfac(w) + i (W3 - w) h)/Phi, h = r + 2 log r (near-horizon fill refitted)."""
    pa, near, ta, tb, t_aux, R_aux, r_nodes, fill = geo
    nfar = int(np.sum(~near))
    Qfar, Qaux = Q[:nfar], Q[nfar:]
    ws = W3 if wsrc is None else wsrc
    Phi, lnfac = pa.Phi_and_lnP(ws, -2, m3)
    class _P: pass
    aux = _P(); aux.chi, aux.rp, aux.rm, aux.r = chi, pa.rp, pa.rm, 1 / R_aux
    aux.u = (1 - pa.rp * R_aux) / (1 - pa.rm * R_aux)
    Phi_a, lnfac_a = RM.Path.Phi_and_lnP(aux, ws, -2, m3)
    if wsrc is not None:
        lnfac = lnfac + 1j * (W3 - ws) * (pa.r + 2 * np.log(pa.r))
        lnfac_a = lnfac_a + 1j * (W3 - ws) * (aux.r + 2 * np.log(aux.r))
    out = {}
    for l in range(2, lmax + 1):
        A, ls, b = M.spheroidal(-2, l, m3, chi * W3)
        Sl = np.array([M.spheroidal_jet(-2, m3, ls, b, J.Jet.var(t_, 1, 1)).val for t_ in th])
        norm = np.sum(wq * Sl * Sl)
        G = np.zeros((len(KEYS), pa.t.size), complex)
        for ic in range(len(KEYS)):
            g = np.zeros(pa.t.size, complex)
            g[~near] = -4 * np.pi * ((Qfar[:, :, ic] * (wq * Sl)).sum(axis=1) / norm) * np.exp(lnfac[~near]) / Phi[~near]
            ga = -4 * np.pi * ((Qaux[:, :, ic] * (wq * Sl)).sum(axis=1) / norm) * np.exp(lnfac_a) / Phi_a
            xs = (2 * t_aux - (ta + tb)) / (tb - ta)
            cr = np.polynomial.chebyshev.chebfit(xs, ga.real, fill["ndeg"]); ci = np.polynomial.chebyshev.chebfit(xs, ga.imag, fill["ndeg"])
            xn = (2 * pa.t[near] - (ta + tb)) / (tb - ta)
            g[near] = np.polynomial.chebyshev.chebval(xn, cr) + 1j * np.polynomial.chebyshev.chebval(xn, ci)
            G[ic] = g
        cL = np.array([sum(bL for L, bL in zip(ls, b) if int(L) == LL) / (4 * W3 * W3) for LL in (2, 3)])
        out[l] = (A, cL, G)
    return out


def e1_row(pa):
    I = np.eye(pa.t.size)
    return np.array([RM.bary_eval(pa.x, pa.wb, I[:, j], 1.0) for j in range(pa.t.size)])


def response(pa, e1, chi, m3, srcs, ws, only_l=None, band=None, nb=5):
    """Z[iw, channel, L-index] (L = 2, 3) for the fixed sources, operator at each w.  With band (node -> band index):
    also the (2,2) full-channel contributions per radial band, sum_{j in band} w_j g_j with w = A^-T e1."""
    out = np.zeros((len(ws), len(KEYS), 2), complex)
    ob = np.zeros((len(ws), nb), complex)
    for l, (A0, cL, G) in srcs.items():
        if only_l is not None and l != only_l:
            continue
        Gf = (MULT[:, None] * G).sum(axis=0)
        for iw, w in enumerate(ws):
            Aw = M.spheroidal(-2, l, m3, chi * w)[0]
            Aop = pa.operator(M.leaver_c(w, chi, -2, m3, Aw))
            f1 = e1 @ np.linalg.solve(Aop, G.T)
            out[iw] += f1[:, None] * cL[None, :]
            if band is not None:
                wv = np.linalg.solve(Aop.T, e1) * Gf * cL[0]
                for k in range(nb):
                    ob[iw, k] += wv[band == k].sum()
    return (out, ob) if band is not None else out


def moments(fun, c, rho, K=24, off=0.37):
    th = off + 2 * np.pi * np.arange(K) / K
    z = rho * np.exp(1j * th)
    Z = fun(c + z)                                   # (K, ...)
    sh = (K,) + (1,) * (Z.ndim - 1)
    m0 = Z.mean(axis=0)
    m1 = (z.reshape(sh) * Z).mean(axis=0)
    m2 = ((z * z).reshape(sh) * Z).mean(axis=0)
    return m0, m1, m2


def qnm_set(chi):
    f = os.environ.get("MIXED_QNMFILE", str(MD.DATA / "qnm_220_221.json"))
    d = json.load(open(f))["%.6f" % chi]
    w0, w1 = complex(*d["0"]), complex(*d["1"])
    try:
        w2 = M.qnm(chi, 2, 2, 2, -2, w1 + (w1 - w0))[0]
        if min(abs(w2 - w1), abs(w2 - w0)) < 0.3 * abs(w1 - w0):
            w2 = None
    except Exception:
        w2 = None
    return w0, w1, w2


def main():
    if len(sys.argv) < 7:
        raise SystemExit("Supply chi, cubic radial/angular sizes, angular truncation, neutral and fourth-harmonic field tags.")
    from pathlib import Path
    field_dir = Path(__file__).resolve().parents[1] / "data"
    fields = [field_dir / ("X_" + tag + ext) for tag in sys.argv[5:7] for ext in (".npy", ".json")]
    fields.append(field_dir / ("parents_chi%.4f.json" % float(sys.argv[1])))
    missing = [p.name for p in fields if not p.is_file()]
    if missing:
        raise SystemExit("Metric fields required for source reconstruction: " + ", ".join(missing)
                         + ". For the shipped source, run third_order_kerr/pole_background/residue_functional.py.")
    chi, Nt3, nth3, lmax = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    tag0, tag4 = sys.argv[5], sys.argv[6]
    ref = sys.argv[7] if len(sys.argv) > 7 else None
    beta = -50.0
    md0 = MD.get_mode(chi, 0)
    W3, m3 = 2 * md0.w - np.conj(md0.w), 2
    w0, w1, w2 = qnm_set(chi)
    Dl = W3 - w1
    x, wq = np.polynomial.legendre.leggauss(nth3)
    th = np.arccos(x)
    geo = geometry(chi, beta, Nt3)
    pa = geo[0]
    cache = MD.DATA / ("poleQ_chi%.4f_N%d_th%d_%s_U%.3f.npz" % (chi, Nt3, nth3, tag0, geo[-1]["ULO"]))
    Q, tnode = node_values(chi, beta, Nt3, nth3, tag0, tag4, geo[6], th, cache)
    print("chi %g  W3 %.10f%+.10fi  w221 %.10f%+.10fi  Delta %.4e%+.4ei  w222 %s  nodes %.0fs" % (
        chi, W3.real, W3.imag, w1.real, w1.imag, Dl.real, Dl.imag, "%.6f%+.6fi" % (w2.real, w2.imag) if w2 is not None else "-", tnode), flush=True)
    srcs = sources(chi, W3, m3, geo, Q, th, wq, lmax)
    e1 = e1_row(pa)
    res = dict(chi=chi, Nt3=Nt3, nth3=nth3, lmax3=lmax, tag0=tag0, tag4=tag4, fill=geo[-1], W3=[W3.real, W3.imag],
               w220=[w0.real, w0.imag], w221=[w1.real, w1.imag], w222=None if w2 is None else [w2.real, w2.imag],
               Delta=[Dl.real, Dl.imag], keys=KEYS, construct="g fixed (Leaver-factored), operator at w with A(chi w)")
    # 1. self-check at W3
    ZW = response(pa, e1, chi, m3, srcs, [W3])[0]                 # (channels, 2)
    full = lambda Z: (MULT[:, None] * Z).sum(axis=0) if Z.ndim == 2 else (MULT[None, :, None] * Z).sum(axis=1)
    ZW_full = full(ZW)
    res["Z_W3_native"] = [[z.real, z.imag] for z in ZW_full]
    if ref:
        d = json.load(open(ref))
        dev = max(abs(complex(*d["channels"][k][L]) - ZW[ic, iL]) for ic, k in enumerate(KEYS) for iL, L in enumerate((2, 3)))
        zr = sum(MULT[ic] * complex(*d["channels"][k][2]) for ic, k in enumerate(KEYS))
        print("self-check vs %s: max channel deviation %.2e ; native Z22 %s (file %s)" % (os.path.basename(ref)[:40], dev, np.round(ZW_full[0], 8), np.round(zr, 8)), flush=True)
        res["selfcheck_maxdev"] = dev
    # 2. Cauchy moments around the Leaver w221 (l = 2 operator only carries this pole; all l summed for Zreg)
    fun = lambda ws: response(pa, e1, chi, m3, srcs, list(ws))
    out = {}
    for frac in (0.3, 0.6):
        rho = frac * abs(Dl)
        m0, m1, m2 = moments(fun, w1, rho)
        Rch = m1                                               # (channels, 2)
        Rf = full(Rch)
        wp = w1 + full(m2)[0] / Rf[0]
        out[frac] = dict(R=Rf, Rch=Rch, wp=wp, Zreg_c=full(m0))
        print("  rho = %.1f|Delta|: R22 %.6e%+.6ei  R32 %.6e%+.6ei  w_p - w221 %.2e%+.2ei" % (frac, Rf[0].real, Rf[0].imag, Rf[1].real, Rf[1].imag,
                                                                                    (wp - w1).real, (wp - w1).imag), flush=True)
    o = out[0.3]
    R, wp = o["R"], o["wp"]
    Dp = W3 - wp
    Zreg_W3 = ZW_full - R / Dp
    res.update(R=[[z.real, z.imag] for z in R], R_ch={k: [[z.real, z.imag] for z in o["Rch"][ic]] for ic, k in enumerate(KEYS)},
               w_p=[wp.real, wp.imag], R_rho06=[[z.real, z.imag] for z in out[0.6]["R"]],
               w_p_rho06=[out[0.6]["wp"].real, out[0.6]["wp"].imag], Zreg_w221=[[z.real, z.imag] for z in o["Zreg_c"]],
               Zreg_W3=[[z.real, z.imag] for z in Zreg_W3], Delta_p=[Dp.real, Dp.imag])
    RA = (MULT * RULEA)[:, None]
    R_A = (RA * o["Rch"]).sum(axis=0); Z_A = (RA * ZW).sum(axis=0)
    res["ruleA"] = dict(R=[[z.real, z.imag] for z in R_A], Z=[[z.real, z.imag] for z in Z_A], Zreg_W3=[[z.real, z.imag] for z in Z_A - R_A / Dp])
    print("  Z(W3) native %s = R/Delta_p %s + Zreg %s ; |R/Delta_p|/|Z| = %.4f" % (np.round(ZW_full[0], 6), np.round(R[0] / Dp, 6), np.round(Zreg_W3[0], 6),
                                                                                     abs(R[0] / Dp) / abs(ZW_full[0])), flush=True)
    # 2c. neighbouring overtones (2,2,0), (2,2,2), (2,2,3): residues and modal parts R_n/(W3 - w_n)
    poles = {0: w0, 1: w1}
    if w2 is not None:
        poles[2] = w2
        try:
            w3n = M.qnm(chi, 2, 2, 3, -2, w2 + (w2 - w1))[0]
            if min(abs(w3n - p) for p in poles.values()) > 0.3 * abs(w2 - w1):
                poles[3] = w3n
        except Exception:
            pass
    modal = {}
    for n, wn in sorted(poles.items()):
        if n == 1:
            Rn, wpn = R[0], wp
        else:
            rho_n = 0.3 * min(abs(wn - p) for k, p in poles.items() if k != n)
            a0n, a1n, a2n = moments(fun, wn, rho_n)
            Rn = full(a1n)[0]
            wpn = wn + full(a2n)[0] / Rn
        modal[n] = (Rn, wpn, Rn / (W3 - wpn))
        print("  overtone n=%d: w_n %.8f%+.8fi  (w_p - w_n %.1e)  R_n %+.5e%+.5ei  R_n/(W3-w_n) %+.5f%+.5fi" % (
            n, wn.real, wn.imag, abs(wpn - wn), Rn.real, Rn.imag, modal[n][2].real, modal[n][2].imag), flush=True)
    msum = sum(v[2] for v in modal.values())
    print("  sum of modal parts %+.5f%+.5fi ; Z(W3) - sum = %+.5f%+.5fi" % (msum.real, msum.imag, (ZW_full[0] - msum).real, (ZW_full[0] - msum).imag), flush=True)
    res["overtones"] = {str(n): dict(w=[poles[n].real, poles[n].imag], R=[v[0].real, v[0].imag], w_p=[v[1].real, v[1].imag],
                                     part=[v[2].real, v[2].imag]) for n, v in modal.items()}
    res["overtone_remainder"] = [(ZW_full[0] - msum).real, (ZW_full[0] - msum).imag]
    # 2d. 'fixed-T' continuation (same T(r), Leaver form at w): residue at w221 (w221 lies in the half plane where
    #     exp(i(W3-w)h) decays along the contour; w220 does not, so only R221 is defined this way)
    thc = 0.37 + 2 * np.pi * np.arange(24) / 24
    zc = 0.3 * abs(Dl) * np.exp(1j * thc)
    ZT = np.array([full(response(pa, e1, chi, m3, sources(chi, W3, m3, geo, Q, th, wq, lmax, wsrc=w1 + z), [w1 + z])[0]) for z in zc])
    RT = (zc[:, None] * ZT).mean(axis=0)
    wpT = w1 + (zc * zc * ZT[:, 0]).mean() / RT[0]
    print("  fixed-T continuation: R221 %+.5e%+.5ei (fixed-g %+.5e%+.5ei; ratio %.4f exp(%+.1f deg i)) ; R/Delta %+.3f%+.3fi ; w_p - w221 %.1e" % (
        RT[0].real, RT[0].imag, R[0].real, R[0].imag, abs(RT[0] / R[0]), np.degrees(np.angle(RT[0] / R[0])), (RT[0] / Dp).real, (RT[0] / Dp).imag, abs(wpT - w1)), flush=True)
    res["fixedT"] = dict(R=[[z.real, z.imag] for z in RT], w_p=[wpT.real, wpT.imag])
    # 2b. radial bands of |r - r+| (as third_split.py): residue and background per band
    eps = np.sqrt(1 - chi * chi)
    dr = np.abs(pa.r - pa.rp)
    edges = [0, eps, 1.0, 1 / eps, 10 / eps, np.inf]
    band = np.digitize(dr, edges[1:-1]); band[geo[1]] = 0
    bW = response(pa, e1, chi, m3, srcs, [W3], band=band)[1][0]
    thc = 0.37 + 2 * np.pi * np.arange(24) / 24
    zc = 0.3 * abs(Dl) * np.exp(1j * thc)
    bC = response(pa, e1, chi, m3, srcs, list(w1 + zc), band=band)[1]
    Rb = (zc[:, None] * bC).mean(axis=0)
    Zb_reg = bW - Rb / Dp
    res["bands"] = dict(edges=[float(e) for e in edges[:-1]], Z_W3=[[z.real, z.imag] for z in bW], R=[[z.real, z.imag] for z in Rb],
                        Zreg_W3=[[z.real, z.imag] for z in Zb_reg])
    print("  bands (|r-r+| edges 0, eps, 1, 1/eps, 10/eps): sum Z - Z(W3) %.1e ; sum R - R %.1e" % (abs(bW.sum() - ZW_full[0]), abs(Rb.sum() - R[0])), flush=True)
    for k in range(len(Rb)):
        print("     band %d: Z %+.4e%+.4ei  R %+.4e%+.4ei  Zreg %+.4e%+.4ei" % (k, bW[k].real, bW[k].imag, Rb[k].real, Rb[k].imag, Zb_reg[k].real, Zb_reg[k].imag), flush=True)
    # 3. window fit on rings around w_p
    dother = min(abs(w0 - w1), abs(w2 - w1) if w2 is not None else 9.0)
    ss = [s for s in (0.5, 1, 2, 4, 8, 16, 32) if s * abs(Dl) <= 0.3 * dother]
    ang = 0.11 + 2 * np.pi * np.arange(12) / 12
    pts = np.array([wp + s * abs(Dl) * np.exp(1j * a) for s in ss for a in ang])
    Zp = full(fun(pts))                                       # (npts, 2)
    fits = {}
    for npoly in (1, 2):
        Amat = np.column_stack([1 / (pts - wp)] + [(pts - W3) ** k for k in range(npoly + 1)])
        for iL in (0, 1):
            coef, *_ = np.linalg.lstsq(Amat, Zp[:, iL], rcond=None)
            resid = Zp[:, iL] - Amat @ coef
            rel = np.abs(resid) / np.abs(Zp[:, iL])
            fits["poly%d_L%d" % (npoly, iL + 2)] = dict(R=[coef[0].real, coef[0].imag], Zreg_W3=[coef[1].real, coef[1].imag],
                                                       a1=[coef[2].real, coef[2].imag], rel_rms=float(np.sqrt(np.mean(rel ** 2))), rel_max=float(rel.max()))
    res["window"] = dict(s=ss, n_angles=12, dother=dother, fits=fits)
    f1 = fits["poly1_L2"]; f2 = fits["poly2_L2"]
    print("  window s = %s |Delta| (cap 0.3 x %.3e): linear bg: R %.6e%+.6ei Zreg(W3) %.6f%+.6fi rel rms %.1e max %.1e ; quadratic bg: R %.6e%+.6ei rel max %.1e" % (
        ss, dother, f1["R"][0], f1["R"][1], f1["Zreg_W3"][0], f1["Zreg_W3"][1], f1["rel_rms"], f1["rel_max"], f2["R"][0], f2["R"][1], f2["rel_max"]), flush=True)
    # 4. pole placement vs radial resolution (test source, l = 2 operator)
    A2 = srcs[2][0]
    wps = {}
    for N in sorted(set([Nt3, 60, 80, 100, 140])):
        pN = RM.Path(chi, beta, N)
        e1N = e1_row(pN)
        gt = (1 + pN.u) * np.exp(0.3j * pN.u)
        def fN(ws):
            r = []
            for w in ws:
                Aw = M.spheroidal(-2, 2, m3, chi * w)[0]
                r.append(e1N @ np.linalg.solve(pN.operator(M.leaver_c(w, chi, -2, m3, Aw)), gt))
            return np.array(r)
        a0, a1_, a2_ = moments(fN, w1, 0.3 * abs(Dl))
        wps[N] = w1 + a2_ / a1_
        print("  Nt3 = %3d: discrete w221 - Leaver = %.2e%+.2ei  (|.|/|Delta| = %.1e)" % (N, (wps[N] - w1).real, (wps[N] - w1).imag, abs(wps[N] - w1) / abs(Dl)), flush=True)
    res["pole_vs_Nt3"] = {str(N): [(v - w1).real, (v - w1).imag] for N, v in wps.items()}
    outp = MD.DATA / ("pole_chi%.4f_N%d_th%d_%s_U%.3f.json" % (chi, Nt3, nth3, tag0, geo[-1]["ULO"]))
    json.dump(res, open(outp, "w"), indent=1)
    print("written", outp, flush=True)


if __name__ == "__main__":
    main()
