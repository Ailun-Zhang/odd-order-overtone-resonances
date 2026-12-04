'Resolve r2.'
import sys
import numpy as np
import third_solver as TS
import metric2d as MD
import pmodes as PM
import quadratic_radial as R2

chi, beta, N, nth, spec = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
show = sys.argv[6].split(",") if len(sys.argv) > 6 else None
pairs = R2.pairs_of(spec)
gr = TS.Grid(chi, beta, N, nth)
Q = np.load(MD.DATA / ("Q2_chi%.4f_b%d_N%d_th%d_%s.npz" % (chi, int(beta), N, nth, spec.replace(",", "_"))))["Q"]
FILLS = [TS.ACCURATE_FILL, (0.05, 0.6, 11), (0.04, 0.6, 12), (0.03, 0.5, 12), (0.03, 0.6, 14), (0.04, 0.5, 10)]
for ic, (a, b, c) in enumerate(pairs):
    if show and "%sx%s" % (a, b) not in show:
        continue
    ma, mb = PM.get(chi, a.lstrip("UB")), PM.get(chi, b.lstrip("UB"))
    W, m = ma.w + mb.w, ma.m + mb.m
    print("pair %sx%s chi=%g N=%d nth=%d W=%s" % (a, b, chi, N, nth, np.round(W, 6)))
    for fl in FILLS:
        H, det = TS.solve(gr, W, m, Q[:, :, ic], lmax=max(10, m + 5), return_details=True, fill=fl)
        print("   fill %-16s R%d%d = %s  dH_fit %.1e" % (str(fl), m, m, np.round(H[m], 9), float(np.max(det['dH_fit']))))
