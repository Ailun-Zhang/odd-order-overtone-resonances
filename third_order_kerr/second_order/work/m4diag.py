"""Diagnostics of stored m = 4 second-order metrics.
  python -B m4diag.py res TAG [workers]            exact-jet residual of G'[h~] = -G''[x,y] off the collocation grid
  python -B m4diag.py strain TAG [Mx ta lmax]      (L,4) strains from psi4[h~] (Chebyshev continuation to t = 1)
  python -B m4diag.py cmp TAG1 TAG2                pointwise comparison: tetrad components of h~ (same gauge) and the
                                                   gauge invariants rho^-4 psi4[h~], psi0[h~] (any gauges)
Results are appended to data/diag_<TAG>.json."""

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
import m4lib as L

TS_RES = [0.005, 0.02, 0.06, 0.13, 0.37, 0.61, 0.83, 0.95, 0.99]
TH_RES = [0.25, 0.9, 1.6, 2.3, 2.9]
TS_CMP = [0.03, 0.08, 0.2, 0.45, 0.7, 0.9, 0.98]
TH_CMP = [0.3, 1.1, 1.9, 2.8]
REF = {  # scoping psi4-route (4,4) H- strains at chi = 0.692085 (N = 56, beta_R = -50), unit-pair normalization (UB / 2)
    0.692085: {"UU": 0.12337315592655552 - 0.0012221714932222078j, "UB": (0.016238930321990405 - 0.0015120035320036775j) / 2,
               "BB": 0.0},
    0.0: {"UU": 0.1365945558 - 0.0114388202j, "UB": (0.0165280722 + 0.0009949053j) / 2, "BB": 0.0}}
KMY = {"UU": 0.123549 - 0.001319j, "UB": (0.016209 - 0.001489j) / 2}
NAMES = ["UU", "UB", "BB"]


def _dump(tag, key, val):
    p = L.DATA / ("diag_%s.json" % tag)
    d = json.load(open(p)) if p.exists() else {}
    d[key] = val
    json.dump(d, open(p, "w"), indent=1)


def cres(z):
    return [float(np.real(z)), float(np.imag(z))]


def run_res(tag, workers=8, far=False, near=False):
    t0 = time.time()
    TSR = [0.995, 0.999, 0.9995] if far else ([0.005, 0.01, 0.015, 0.02, 0.03, 0.045] if near else TS_RES)
    jobs = [(tag, t, th) for t in TSR for th in TH_RES]
    with ProcessPoolExecutor(L.nworkers(workers)) as ex:
        out = list(ex.map(L.einstein_res_point2, jobs, chunksize=1))
    R = np.array([[o[ip][0] for ip in range(3)] for o in out]).reshape(len(TSR), len(TH_RES), 3)
    RT = np.array([[o[ip][1] for ip in range(3)] for o in out]).reshape(len(TSR), len(TH_RES), 3)
    print("%s off-grid Einstein residual per t, max over th=%s (UU, UB, BB)   [%.0fs]" % (tag, TH_RES, time.time() - t0))
    print("   columns: |G'[h~]-S|/|S|_local  ||  |G'[h~]-S| / (sum of |terms| of G'[h~])")
    for a, t in enumerate(TSR):
        print("   t=%.4f  %s  ||  %s" % (t, "  ".join("%.1e" % R[a, :, ip].max() for ip in range(3)),
                                         "  ".join("%.1e" % RT[a, :, ip].max() for ip in range(3))))
    i0 = 0 if (far or near) else 2
    bulk = R[i0:].max(axis=(0, 1))
    bulkT = RT[i0:].max(axis=(0, 1))
    print("   max over t >= 0.06 (collocated region): rel-to-S " + "  ".join("%s %.1e" % (n, b) for n, b in zip(NAMES, bulk))
          + "   rel-to-terms " + "  ".join("%s %.1e" % (n, b) for n, b in zip(NAMES, bulkT)), flush=True)
    _dump(tag, "offgrid_res_far" if far else ("offgrid_res_near" if near else "offgrid_res"), dict(ts=TSR, ths=TH_RES, R=R.tolist(), RT=RT.tolist(), bulk_max=bulk.tolist(),
                                   bulk_max_terms=bulkT.tolist()))


def run_strain(tag, Mx=32, ta=0.3, lmax=8):
    t0 = time.time()
    bs, X, meta = L.load(tag)
    H = L.strain(tag, lmax=lmax, ta=ta, Mx=Mx)
    ref = dict(REF.get(round(meta["chi"], 6), {}))
    import glob as _g, os as _o
    cands = sorted(_g.glob(str(L.DATA / ("teuk1d_chi%.4f_b%d_N*.npz" % (meta["chi"], int(meta["beta"]))))),
                   key=lambda f: int(_o.path.basename(f).split("_N")[-1].split(".")[0]))
    if cands:                       # same-spin, same-contour 1D psi4 route (unit pair normalization) as reference
        H1 = np.load(cands[-1])["H"]
        ref = {"UU": H1[0, 4], "UB": H1[1, 4], "BB": H1[2, 4]}
        print("   reference: 1D route %s" % _o.path.basename(cands[-1]))
    print("%s strains (unit pair normalization; scoping UB/2), Mx=%d ta=%.2f  [%.0fs]" % (tag, Mx, ta, time.time() - t0))
    for ip, nm in enumerate(NAMES):
        s = "   %s (4,4) %.10f%+.10fi  (5,4) %.3e%+.3ei  (6,4) %.3e%+.3ei" % (nm, H[ip, 4].real, H[ip, 4].imag, H[ip, 5].real,
                                                                           H[ip, 5].imag, H[ip, 6].real, H[ip, 6].imag)
        if nm in ref:
            rv = ref[nm]
            s += "   scoping %.10f%+.10fi, |diff| %.1e" % (np.real(rv), np.imag(rv), abs(H[ip, 4] - rv))
        print(s, flush=True)
    _dump(tag, "strain_Mx%d_ta%.2f" % (Mx, ta), {nm: [cres(H[ip, l]) for l in range(lmax + 1)] for ip, nm in enumerate(NAMES)})


def run_cmp(tag1, tag2, workers=8):
    t0 = time.time()
    jobs = [(tg, t, th) for tg in (tag1, tag2) for t in TS_CMP for th in TH_CMP]
    with ProcessPoolExecutor(L.nworkers(workers)) as ex:
        out = list(ex.map(L.weyl_point, jobs, chunksize=1))
    n = len(TS_CMP) * len(TH_CMP)
    o1, o2 = out[:n], out[n:]
    same_gauge = L.load(tag1)[2]["cset"] == L.load(tag2)[2]["cset"]
    print("cmp %s vs %s  [%.0fs]   per t: max_th rel diff of rho^-4 psi4, psi0%s (UU, UB, BB)" % (
        tag1, tag2, time.time() - t0, ", h tetrad comps" if same_gauge else ""))
    res = {}
    for a, t in enumerate(TS_CMP):
        row = []
        for ip in range(3):
            d4 = d0 = dh = 0.0
            for b in range(len(TH_CMP)):
                k = a * len(TH_CMP) + b
                p4a, p0a, ha = o1[k][ip]
                p4b, p0b, hb = o2[k][ip]
                s4 = max(abs(p4a), 1e-300)
                d4 = max(d4, abs(p4a - p4b) / s4)
                d0 = max(d0, abs(p0a - p0b) / max(abs(p0a), 1e-300))
                dh = max(dh, np.abs(ha - hb).max() / max(np.abs(ha).max(), 1e-300))
            row.append((d4, d0, dh))
        res[str(t)] = row
        print("   t=%.2f  " % t + "   ".join(("%.1e %.1e" % (r[0], r[1])) + (" %.1e" % r[2] if same_gauge else "") for r in row), flush=True)
    _dump(tag1, "cmp_%s" % tag2, res)


def run_cmpjets(tag1, tag2, N=4, workers=1):
    """Convergence of the jets (Taylor coefficients up to total order N of the BL components h_ab, height removed) between
    two solutions in the SAME gauge: per derivative order d, max over points/components of |c1-c2| / max|c1| (order d)."""
    t0 = time.time()
    TS = [0.08, 0.2, 0.45, 0.7, 0.9]
    THS = [0.3, 1.1, 1.9, 2.8]
    jobs = [(tg, t, th, N) for tg in (tag1, tag2) for t in TS for th in THS]
    if L.nworkers(workers) > 1:
        with ProcessPoolExecutor(L.nworkers(workers)) as ex:
            out = list(ex.map(L.jets_point, jobs, chunksize=1))
    else:
        out = [L.jets_point(j) for j in jobs]
    n = len(TS) * len(THS)
    I, Jd = np.indices((N + 1, N + 1))
    D = I + Jd
    print("cmpjets %s vs %s  [%.0fs]: per pair, per derivative order d: max_points max|c1-c2|_d / max|c1|_d" % (
        tag1, tag2, time.time() - t0))
    res = {}
    for ip, nm in enumerate(NAMES):
        row = []
        for d in range(N + 1):
            worst = 0.0
            for k in range(n):
                c1, c2 = out[k][ip], out[n + k][ip]
                sel = (D == d)
                a = np.abs(c1[:, :, sel]).max()
                worst = max(worst, np.abs(c1[:, :, sel] - c2[:, :, sel]).max() / max(a, 1e-300))
            row.append(worst)
        res[nm] = row
        print("   %s  " % nm + "  ".join("d=%d %.1e" % (d, w) for d, w in enumerate(row)), flush=True)
    _dump(tag1, "cmpjets_%s" % tag2, res)


def run_cmp1d(tag, f1d, nth=20, lmax=8, workers=8):
    """psi4[h~] projected on -2S_l4 at the 1D path nodes (|u| >= 0.08) versus the 1D sourced Teukolsky solution f_l(t)."""
    import jets as J
    import modes as M
    import radial_m0 as RM
    t0 = time.time()
    d = np.load(L.DATA / f1d)
    bs, X, meta = L.load(tag)
    assert abs(float(d["beta"]) - meta["beta"]) < 1e-12
    near = d["near"]
    tsel = d["t"][~near]
    xl, wq = np.polynomial.legendre.leggauss(nth)
    th = np.arccos(xl)
    jobs = [(tag, tt, t_) for tt in tsel for t_ in th]
    with ProcessPoolExecutor(L.nworkers(workers)) as ex:
        vals = list(ex.map(L.weyl_point, jobs, chunksize=2))
    P4 = np.array([[v[ip][0] for ip in range(3)] for v in vals]).reshape(len(tsel), nth, 3)
    r = bs.r_of_t(tsel)
    pa = RM.Path(bs.chi, meta["beta"], 4)

    class _P:
        pass
    aux = _P(); aux.chi, aux.rp, aux.rm, aux.r = bs.chi, pa.rp, pa.rm, r
    aux.u = (r - pa.rp) / (r - pa.rm)
    Phi, lnfac = RM.Path.Phi_and_lnP(aux, bs.W, -2, bs.m)
    F = P4 * np.exp(lnfac)[:, None, None]
    print("cmp1d %s vs %s (%d nodes, t in [%.3f, %.3f])  [%.0fs]" % (tag, f1d, len(tsel), tsel.min(), tsel.max(), time.time() - t0))
    out = {}
    for l in range(4, lmax + 1):
        A, ls, b = M.spheroidal(-2, l, bs.m, bs.chi * bs.W)
        Sl = np.array([M.spheroidal_jet(-2, bs.m, ls, b, J.Jet.var(t_, 1, 1)).val for t_ in th])
        fl = np.einsum('atp,t->ap', F, wq * Sl) / np.sum(wq * Sl * Sl)
        row = []
        for ip in range(3):
            g = d["f_%d_%d" % (ip, l)][~near]
            sc = np.abs(g).max()
            row.append((float(np.abs(fl[:, ip] - g).max() / max(sc, 1e-300)), float(sc)))
        out[l] = row
        print("   l=%d  " % l + "   ".join("%s max|f2D-f1D|/max|f1D| %.1e (max|f1D| %.2e)" % (n, a, s) for n, (a, s) in zip(NAMES, row)), flush=True)
    _dump(tag, "cmp1d_%s" % f1d, out)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "cmp1d":
        run_cmp1d(sys.argv[2], sys.argv[3])
    elif cmd == "cmpjets":
        run_cmpjets(sys.argv[2], sys.argv[3])
    if cmd == "res":
        run_res(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8)
    elif cmd == "resfar":
        run_res(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8, far=True)
    elif cmd == "resnear":
        run_res(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8, near=True)
    elif cmd == "strain":
        Mx = int(sys.argv[3]) if len(sys.argv) > 3 else 32
        ta = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
        lmax = int(sys.argv[5]) if len(sys.argv) > 5 else 8
        run_strain(sys.argv[2], Mx, ta, lmax)
    elif cmd == "cmp":
        run_cmp(sys.argv[2], sys.argv[3])
