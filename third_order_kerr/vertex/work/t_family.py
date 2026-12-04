'(a) Kerr-family identities through third order with EXACT parameter derivatives of the BL metric (sympy -> jets).'
import sys
from math import factorial
import numpy as np
import sympy as sp
import jets as J
import kerr_np as KN
import third as T3
import indep as ID
from common import coeff_array

r, th, Ms, As = sp.symbols("r th M a")
Sig = r**2 + As**2 * sp.cos(th)**2
Del = r**2 - 2 * Ms * r + As**2
s2 = sp.sin(th)**2
GBL = {(0, 0): 1 - 2 * Ms * r / Sig, (0, 3): 2 * Ms * As * r * s2 / Sig, (1, 1): -Sig / Del, (2, 2): -Sig,
       (3, 3): -((r**2 + As**2)**2 - Del * As**2 * s2) * s2 / Sig}
MODS = [{"sin": J.sin, "cos": J.cos}]


def deriv_funcs(chi, pq_list):
    out = {}
    for p, q in pq_list:
        comps = {}
        for k, e in GBL.items():
            d = sp.diff(e, Ms, p, As, q) / (factorial(p) * factorial(q))
            d = sp.simplify(d.subs({Ms: 1, As: sp.nsimplify(chi)}))
            if d != 0:
                comps[k] = sp.lambdify((r, th), d, modules=MODS, cse=True)
        out[(p, q)] = comps
    return out


def field(K, comps):
    Z = J.Jet.const(0.0, K.N)
    h = [[Z] * 4 for _ in range(4)]
    for (i, j), f in comps.items():
        v = f(K.r, K.th)
        if not isinstance(v, J.Jet):
            v = J.Jet.const(complex(v), K.N)
        h[i][j] = h[j][i] = v
    return (h, 0.0, 0)


def resid(terms, n):
    arrs = [c * coeff_array(T, n) for c, T in terms]
    tot = sum(arrs)
    return np.abs(tot).max() / max(np.abs(x).max() for x in arrs), max(np.abs(x).max() for x in arrs)


PQ = [(1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
for chi, pts in [(0.692085, [(3.3, 1.1), (1.9, 0.4), (9.0, 2.7), (4.0 * np.exp(0.5j * np.pi * 50 / 90), 1.3)]),
                 (0.0, [(3.3, 1.1), (2.3, 0.7)])]:
    fn = deriv_funcs(chi, PQ)
    for (r0, th0) in pts:
        N = 6
        K = KN.Kerr(chi, r0, th0, N)
        n = N - 2
        g = {pq: field(K, fn[pq]) for pq in PQ}
        G1A = {pq: ID.einstein1(K, g[pq]) for pq in PQ}
        G1B = {pq: T3.einstein1(K, g[pq]) for pq in PQ}
        def G2A(x, y): return ID.einstein2(K, g[x], g[y])
        def G2B(x, y): return T3.einstein2(K, g[x], g[y])
        def G3(x, y, z): return T3.einstein3(K, g[x], g[y], g[z])
        tag = "chi=%.6f r=%s th=%.2f" % (chi, np.round(r0, 4), th0)
        for lab, G1, G2 in [("A (G',G'' scoping; G''' vertex)", G1A, G2A), ("B (all vertex)", G1B, G2B)]:
            res = {}
            res["(2,0)"] = resid([(1, G1[(2, 0)]), (1, G2((1, 0), (1, 0)))], n)
            res["(1,1)"] = resid([(1, G1[(1, 1)]), (2, G2((1, 0), (0, 1)))], n)
            res["(0,2)"] = resid([(1, G1[(0, 2)]), (1, G2((0, 1), (0, 1)))], n)
            res["(3,0)"] = resid([(1, G1[(3, 0)]), (2, G2((1, 0), (2, 0))), (1, G3((1, 0), (1, 0), (1, 0)))], n)
            res["(0,3)"] = resid([(1, G1[(0, 3)]), (2, G2((0, 1), (0, 2))), (1, G3((0, 1), (0, 1), (0, 1)))], n)
            res["(1,2)"] = resid([(1, G1[(1, 2)]), (2, G2((1, 0), (0, 2))), (2, G2((0, 1), (1, 1))),
                                  (3, G3((1, 0), (0, 1), (0, 1)))], n)
            res["(2,1)"] = resid([(1, G1[(2, 1)]), (2, G2((0, 1), (2, 0))), (2, G2((1, 0), (1, 1))),
                                  (3, G3((0, 1), (1, 0), (1, 0)))], n)
            print(tag, lab, " ".join("%s %.1e" % (k, v[0]) for k, v in res.items()), flush=True)
