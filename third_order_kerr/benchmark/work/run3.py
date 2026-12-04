'Third-order 00c1-type channel driver (benchmark): cubic source of the I0 I0 conj(I_n3) helicity channels on an same_sign\nthird_solver grid, Teukolsky solve with several near-horizon fills, per-channel (2,2)/(3,2) strains and z.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import os
import json
import time
from pathlib import Path
import numpy as np
import speedups  # noqa: F401  (benchmark: exact-arithmetic speedups of parents/angular jets)
from concurrent.futures import ProcessPoolExecutor
import teuk as TK
import kerr_np as KN
import parents as PA
import basis2d as B2
import radial_third_solver as TS     # Third-order radial solver with near-horizon source extrapolation.
import metric2d as MD
import tensor_vertex as T3

CHANNELS = [("U+", "U+", "U-"), ("U+", "U+", "B-"), ("U+", "B+", "U-"), ("U+", "B+", "B-"), ("B+", "B+", "U-"), ("B+", "B+", "B-")]
MULT = [1, 1, 2, 2, 1, 1]
NAMES = ["UUU", "UUB", "UBU", "UBB", "BBU", "BBB"]
# near-horizon fills (ufill, ufit_hi, nfit): same_sign default first, then mixed's window [0.2, 0.7] and neighbours
FILLS = [(0.10, 0.7, 9), (0.12, 0.7, 9), (0.10, 0.7, 8), (0.10, 0.6, 9), (0.12, 0.7, 10), (0.06, 0.6, 10), (0.08, 0.6, 11), (0.15, 0.7, 9)]
NVAR = 5          # FILLS[0] = same_sign production default; FILLS[1:5] = same_sign DEFAULT_VARIANTS (error bar); then diagnostics
if os.environ.get("BENCHMARK_FILLS"):      # e.g. "0.012,0.2,8;0.015,0.3,9;..." (first = reported, first NVAR = error bar)
    FILLS = [tuple(float(v) if i < 2 else int(v) for i, v in enumerate(f.split(","))) for f in os.environ["BENCHMARK_FILLS"].split(";")]
    NVAR = min(int(os.environ.get("BENCHMARK_NVAR", str(len(FILLS)))), len(FILLS))
R29 = dict(UUU=-0.0034654632 + 0.0036293685j, UUB=0.0198125373 + 0.0059687050j, UBU=(0.0110709645 + 0.0067216513j) / 2,
           UBB=(0.0026713664 - 0.0041584811j) / 2, BBU=0.0039164665 - 0.0014895238j, BBB=0.0, EEE=0.0340058715 + 0.0106717167j)
_CACHE = {}


def load2(tag):
    if tag in _CACHE:
        return _CACHE[tag]
    meta = json.load(open(MD.DATA / ("X_%s.json" % tag)))
    X = np.load(MD.DATA / ("X_%s.npy" % tag))
    bs = B2.Basis(meta["chi"], meta["beta"], complex(*meta["W"]), meta["m"], meta["Nt"], meta["Nth"], tuple(meta["q"]),
                  spin=meta["spin"], ph=meta["ph"])
    bs.cset = meta.get("cset", "n6")
    _CACHE[tag] = (bs, X, meta)
    return _CACHE[tag]


def node(args):
    chi, n3, r0, th0, tag0, tag4 = args
    N = 6
    md0, md3 = MD.get_mode(chi, 0), MD.get_mode(chi, n3)
    K = KN.Kerr(chi, r0, th0, N, height=True)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=True)
    p0 = PA.four(md0, K, Kc)
    p3 = PA.four(md3, K, Kc) if n3 != 0 else p0
    par = {"U+": p0["U+"], "B+": p0["B+"], "U-": p3["U-"], "B-": p3["B-"]}
    h2 = {}
    for tag in (tag0, tag4):
        bs, X, meta = load2(tag)
        hs = MD.field_jets_all(bs, X, r0, th0, N)
        for ip, (p, q) in enumerate(meta["pairs"]):
            h2[(p, q)] = h2[(q, p)] = (hs[ip], bs.W, bs.m)
    out = []
    for (x1, x2, x3) in CHANNELS:
        S = T3.channel_source(K, par[x1], par[x2], par[x3], h2[(x2, x3)], h2[(x1, x3)], h2[(x1, x2)], n=2)
        W3 = par[x1][1] + par[x2][1] + par[x3][1]
        m3 = par[x1][2] + par[x2][2] + par[x3][2]
        T4 = TK.T4_np(K, [[x * (1.0 / (8 * np.pi)) for x in row] for row in S], W3, m3)
        out.append((K.Sig * 2 * (K.rho ** -4) * T4).val)
    return out


def grid_of(chi, beta, N, nth):
    return TS.Grid(chi, beta, N, nth, ucut=float(os.environ.get("BENCHMARK_UCUT", "0.03")),
                   umax=float(os.environ.get("BENCHMARK_UMAX", "0.7")), naux=int(os.environ.get("BENCHMARK_NAUX", "36")))


def run(chi, n3, beta, N, nth, tag0, tag4, lmax=6):
    workers = int(os.environ.get("BENCHMARK_WORKERS", "3"))
    gr = grid_of(chi, beta, N, nth)
    md0, md3 = MD.get_mode(chi, 0), MD.get_mode(chi, n3)
    W3 = 2 * md0.w - np.conj(md3.w)
    gtag = "u%g" % gr.ucut if (gr.umax, gr.naux) == (0.7, 36) else "u%g_%g_%d" % (gr.ucut, gr.umax, gr.naux)
    fn = MD.DATA / ("Q3_chi%.4f_n%d_b%d_N%d_th%d_%s_%s__%s.npz" % (chi, n3, int(beta), N, nth, gtag, tag0, tag4))
    if fn.exists():
        Q = np.load(fn)["Q"]
    else:
        t0 = time.time()
        jobs = [(chi, n3, r0, t_, tag0, tag4) for r0 in gr.radii() for t_ in gr.th]
        os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        with ProcessPoolExecutor(workers) as ex:
            vals = list(ex.map(node, jobs, chunksize=1))
        Q = np.array(vals).reshape(len(gr.radii()), nth, len(CHANNELS))
        np.savez(fn, Q=Q, radii=gr.radii(), th=gr.th)
        print("source nodes: %d in %.0f s -> %s" % (len(jobs), time.time() - t0, fn.name), flush=True)
    print("chi=%g n3=%d beta=%g N=%d nth=%d Omega3=%s (arg %.3f) m0=%s m4=%s" % (chi, n3, beta, N, nth, np.round(W3, 8),
          np.degrees(np.angle(W3)), tag0, tag4))
    res = {}
    for fl in FILLS:
        H = TS.solve(gr, W3, 2, Q, lmax=lmax, fill=fl, variants=[])
        z = sum(MULT[i] * H[i, 2] for i in range(len(CHANNELS)))
        res[fl] = (H, z)
        print("  fill %s: z22 = %s  z32 = %s  z42 = %s  BBB22 %.2e" % (fl, np.round(z, 10),
              np.round(sum(MULT[i] * H[i, 3] for i in range(6)), 10), np.round(sum(MULT[i] * H[i, 4] for i in range(6)), 10),
              abs(H[5, 2])))
    H, z = res[FILLS[0]]
    spread = max(abs(res[f][1] - z) for f in FILLS[1:NVAR])
    print("  per channel (fill %s), (2,2) H- strain; helicity chi=0 value for comparison when chi=0:" % (FILLS[0],))
    for i, nm in enumerate(NAMES):
        ref = R29[nm] if chi == 0 and n3 == 1 else None
        print("   %s x%d  H22 %s  H32 %s%s" % (nm, MULT[i], np.round(H[i, 2], 10), np.round(H[i, 3], 10),
              ("   helicity %s |d| %.1e" % (np.round(ref, 10), abs(H[i, 2] - ref))) if ref is not None else ""))
    if chi == 0 and n3 == 1:
        print("  z22 = %s  helicity/KY %s  |d| %.2e (rel %.1e); fill spread %.1e" % (np.round(z, 10), R29["EEE"], abs(z - R29["EEE"]),
              abs(z - R29["EEE"]) / abs(R29["EEE"]), spread))
    else:
        print("  z22 = %s ; fill spread %.1e" % (np.round(z, 10), spread))
    out = dict(chi=chi, n3=n3, beta=beta, N=N, nth=nth, tag0=tag0, tag4=tag4, W3=[W3.real, W3.imag],
               fills={str(f): dict(z=[res[f][1].real, res[f][1].imag],
                                   H22={nm: [res[f][0][i, 2].real, res[f][0][i, 2].imag] for i, nm in enumerate(NAMES)},
                                   H32={nm: [res[f][0][i, 3].real, res[f][0][i, 3].imag] for i, nm in enumerate(NAMES)},
                                   H42={nm: [res[f][0][i, 4].real, res[f][0][i, 4].imag] for i, nm in enumerate(NAMES)})
                      for f in FILLS})
    json.dump(out, open(MD.DATA / ("z3_" + fn.stem[3:] + ".json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    a = sys.argv
    run(float(a[1]), int(a[2]), float(a[3]), int(a[4]), int(a[5]), a[6], a[7], int(a[8]) if len(a) > 8 else 6)
