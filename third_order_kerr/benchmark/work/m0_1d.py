'1D second-order m=0 solves of the n_a x conj(n_b) helicity pairs on one contour, psi4 AND psi4bar parts.\npsi4bar of an m=0 field obeys the conj-world Teukolsky equation = the normal one with theta -> pi - theta (same radial\noperator, same W), so it is solved on the same contour with sources Sigma 2 rhob^-4 T4bar and angular functions\nS_l(pi - theta) (no mirror contour needed).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import os
import time
import numpy as np
import m0lib as L
import metric2d as MD
import third_solver as TS

R22 = {2: 0.01760223 + 0.08292667j, 3: 0.00690640 + 0.00362562j, 4: -0.00016373 - 0.00171991j}


def main():
    a = sys.argv
    chi, na, nb, beta, N, nth, lmax = float(a[1]), int(a[2]), int(a[3]), float(a[4]), int(a[5]), int(a[6]), int(a[7])
    f0file = a[8] if len(a) > 8 else None
    label = float(a[9]) if len(a) > 9 else 0.0
    bar = os.environ.get("BENCHMARK_NOBAR", "0") != "1"
    W = L.omega2(chi, na, nb)
    grid = TS.Grid(chi, beta, N, nth)
    tagQ = "chi%.4f_n%d%d_b%g_N%d_th%d%s" % (chi, na, nb, beta, N, nth, "_bar" if bar else "")
    fnQ = MD.DATA / ("Q1d_%s.npz" % tagQ)
    t0 = time.time()
    if fnQ.exists():
        Q = np.load(fnQ)["Q"]
    else:
        Q = L.sources(chi, na, nb, grid, bar=bar)
        np.savez(fnQ, Q=Q, radii=grid.radii(), th=grid.th, W=W)
    print("W2 = %s (arg %.4f deg), beta %g, N %d, nth %d, bar %s; sources %.0fs" % (np.round(W, 10), np.degrees(np.angle(W)),
          beta, N, nth, bar, time.time() - t0), flush=True)
    parts = [("", Q[:, :, :4], False)] + ([("b", Q[:, :, 4:], True)] if bar else [])
    f0t = {}
    if f0file:
        d = np.load(MD.DATA / f0file)
        for p, _, _ in parts:
            f0t[p] = {l: d["f0%s_%d" % (p, l)] for l in range(2, lmax + 1)}
    tag = tagQ + ("_pin%s" % os.path.splitext(f0file)[0].replace("m01d_", "") if f0file else "_plain")
    save = dict(W=W, beta=beta, N=N, nth=nth, lmax=lmax, x=grid.pa.x, wb=grid.pa.wb)
    w1d = dict(x=grid.pa.x, wb=grid.pa.wb, beta=beta, Nt=N, lmax=lmax, lips=np.array([label]), W=W)
    for p, Qp, refl in parts:
        out, H = L.solve_all(grid, W, 0, Qp, lmax, f0_target=f0t.get(p), reflect=refl)
        Hv = [L.solve_all(grid, W, 0, Qp, lmax, f0_target=f0t.get(p), fill=fl, reflect=refl)[1] for fl in TS.DEFAULT_VARIANTS]
        dH = np.max([np.abs(H - x) for x in Hv], axis=0)
        save["H" + p] = H
        save["dH" + p] = dH
        for l, o in out.items():
            save["F%s_%d" % (p, l)] = o["F"]
            save["f0%s_%d" % (p, l)] = o["f0"]
            save["f1%s_%d" % (p, l)] = o["f1"]
            save["res%s_%d" % (p, l)] = o["res"]
            for ip in range(len(L.PAIRS)):
                w1d["f%s_%d_%g_%d" % (p, ip, label, l)] = o["F"][:, ip]
        name = "psi4" if p == "" else "psi4bar (S_l(pi-th) basis)"
        print(" %s part:" % name)
        for ip, (pp, qq) in enumerate(L.PAIRS):
            print("  %s%s  H20 %s  H30 %s  H40 %s  (dH_fit %.1e)  f0(l=2) %s" % (pp, qq, np.round(H[ip, 2], 10),
                  np.round(H[ip, 3], 10), np.round(H[ip, 4], 10), dH[ip, 2:5].max(), np.round(out[2]["f0"][ip], 10)))
        if p == "":
            tot = 2 * H.sum(axis=0)
            for Lq in (2, 3, 4):
                extra = "   one_overtone %s |d| %.1e" % (R22[Lq], abs(tot[Lq] - R22[Lq])) if (chi == 0 and na == 0 and nb == 1) else ""
                print("  2*sum H_%d0 = %s%s" % (Lq, np.round(tot[Lq], 10), extra))
        print("  collocation residual (l=2) per pair:", np.array2string(out[2]["res"], precision=1))
    np.savez(MD.DATA / ("m01d_%s.npz" % tag), **save)
    if f0file:
        np.savez(MD.DATA / ("w1d_%s.npz" % tag), **w1d)
    print("saved m01d_%s.npz  %.0fs" % (tag, time.time() - t0))


if __name__ == "__main__":
    main()
