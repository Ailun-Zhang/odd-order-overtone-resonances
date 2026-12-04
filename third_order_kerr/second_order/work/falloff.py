"""Falloff of the h.n=0 second-order fields at scri: max_th |h(e_a,e_b)| * |r|^p along the contour (t -> 1), and the exact
1/r coefficient of each component from the coefficients (u_k = P_k * sum X T_i(2t-1) Y_j, P_k ~ r^q_k, T_i(1) = 1).
Usage: python -B falloff.py TAG"""
import sys
import numpy as np
import modes as M
import kerr_np as KN
import metric2d as MD
import m4lib as L

tag = sys.argv[1]
bs, X, meta = L.load(tag)
names = ["ll", "lm", "lmb", "mm", "mbmb", "mmb"]
TETI = {"ll": 0, "lm": 2, "lmb": 3, "mm": 7, "mbmb": 8, "mmb": 9}      # positions in metric2d.TET
ths = np.linspace(0.15, np.pi - 0.15, 9)
Rabs = [10, 30, 100, 300, 1000]
print("%s: max_th |h_k| |r|^p along the contour (p chosen per component), height factor removed" % tag)
for ip, (p, q) in enumerate(meta["pairs"]):
    rows = {k: [] for k in names}
    for Ra in Rabs:
        # find t with |r(t)| = Ra
        tt = np.linspace(0.5, 0.99999, 200001)
        rr = np.abs(bs.r_of_t(tt))
        t0 = tt[np.argmin(np.abs(rr - Ra))]
        r0 = bs.r_of_t(t0)
        mx = {k: 0.0 for k in names}
        for th0 in ths:
            K, h = MD.field_jets(bs, X[:, ip], r0, th0, 1)
            hv = MD.project(KN.vals(h), MD.tetvals(K))
            for k in names:
                mx[k] = max(mx[k], abs(hv[TETI[k]]))
        for k in names:
            rows[k].append(mx[k])
    print(" %s%s" % (p, q))
    for k in names:
        v = np.array(rows[k])
        slopes = np.log(v[1:] / v[:-1]) / np.log(np.array(Rabs[1:]) / np.array(Rabs[:-1]))
        print("   %-5s |h| at |r|=%s: %s   local slopes %s" % (k, Rabs, " ".join("%.2e" % x for x in v),
                                                             " ".join("%.2f" % s for s in slopes)))
# exact leading (1/r) coefficient of each component: sum_i X[k,i,j]
Xr = X.reshape(len(names), bs.Nt, bs.Nth, X.shape[1])
lead = np.abs(Xr.sum(axis=1)).max(axis=1)       # [k, pair]
scale = np.abs(Xr).max(axis=(1, 2))
print("leading 1/r coefficient max_j |sum_i X[k,i,j]| / max|X[k]| per component (UU, UB, BB):")
for k, nm in enumerate(names):
    print("   %-5s %s" % (nm, "  ".join("%.1e" % (lead[k, ip] / max(np.abs(Xr[:, :, :, ip]).max(), 1e-300)) for ip in range(X.shape[1]))))
