'T parent strain.'
import sys
import numpy as np
import modes as M
import kerr_np as KN
import teuk as TK
import parents as PA
import pmodes as PM

chi = float(sys.argv[1])
keys = sys.argv[2].split(",")
beta = -50.0
rp = 1 + np.sqrt(1 - chi * chi)
ts = [1 - 4e-4, 1 - 2e-4, 1 - 1e-4]
rs = [1 / ((1 / rp) * (1 - t) * np.exp(1j * np.radians(beta) * t)) for t in ts]
nth = 24
x, wq = np.polynomial.legendre.leggauss(nth)
th = np.arccos(x)
for key in keys:
    md = PM.get(chi, key)
    W, m = md.w, md.m
    v = np.zeros((2, len(rs), nth), complex)
    for i, r0 in enumerate(rs):
        for j, t0 in enumerate(th):
            K = KN.Kerr(chi, r0, t0, 2, height=True)
            Kc = KN.Kerr(chi, r0, t0, 2, conj=True, height=True)
            p = PA.four(md, K, Kc)
            v[0, i, j] = TK.psi4_jet(K, p["U+"][0], W, m).val
            v[1, i, j] = TK.psi4_jet(K, p["B+"][0], W, m).val
    A = np.array([[1, 1 / r0, 1 / r0 ** 2] for r0 in rs])
    out = []
    for k in range(2):
        c = np.linalg.solve(A, v[k] * np.array(rs)[:, None])
        Hth = (2 / W ** 2) * 2 ** (2j * W) * c[0]
        out.append({L: 2 * np.pi * np.sum(wq * Hth * M.swsh_vals(-2, L, m, th)) for L in range(max(2, abs(m)), md.l + 3)})
    l0 = md.l
    b = md.bm
    ls = list(md.lsm)
    print("%s: U+ projection on own (%d,%d) = %s (|.-1| %.1e);  mixing h_L/h_l: %s;  b_L/b_l (s=-2): %s;  max |B+ psi4 proj| %.1e" % (
        key, l0, m, np.round(out[0][l0], 9), abs(out[0][l0] - 1),
        "  ".join("L=%d %.5f@%+.2f" % (L, abs(out[0][L] / out[0][l0]), np.degrees(np.angle(out[0][L] / out[0][l0]))) for L in out[0] if L != l0),
        "  ".join("L=%d %.5f@%+.2f" % (L, abs(b[ls.index(L)] / b[ls.index(l0)]), np.degrees(np.angle(b[ls.index(L)] / b[ls.index(l0)]))) for L in out[0] if L != l0),
        max(abs(z) for z in out[1].values())))
