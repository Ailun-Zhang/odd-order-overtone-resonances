"(c) Third-order contracted Bianchi identity.\n (c1) on shell, vacuum QNM parents x1, x2, x3 (G'[x_i] = 0, Kerr G0 = 0): the e1e2e3 part of Div_{g(e)} G[g(e)] = 0 gives\n      6 Div0(G'''[x1,x2,x3]) + 2 sum_i Div_(x_i)(G''[x_j,x_k]) = 0,\n      Div0(T)_b = g^ac D_c T_ab,  Div_(x)(T)_b = -x^ac D_c T_ab - g^ac (C^d_ca T_db + C^d_cb T_ad),\n      C^d_ca = g^de (D_c x_ea + D_a x_ec - D_e x_ca)/2.  G'' from scoping second.py (independent) or third.py.\n (c2) off shell: random non-vacuum h1, h2, h3: every e-coefficient of Div_{g(e)} G[g(e)] computed in the algebra.\nResidual = |sum| / max|term| (c1); max |Div| / max |dG| over all e-components (c2)."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
import kerr_np as KN
import second as SE
import third as T3
from common import CHI, parents, rand_metric

vals = KN.vals


def div_var(K, x, Wx, mx, T, WT, mT):
    gi = vals(K.gi)
    T1 = vals(K.cov1(T, WT, mT))          # T1[c,a,b] = D_c T_ab
    X1 = vals(K.cov1(x, Wx, mx))          # X1[c,a,b] = D_c x_ab
    Tv, xv = vals(T), vals(x)
    xup = gi @ xv @ gi.T
    C = 0.5 * (np.einsum('de,cea->dca', gi, X1) + np.einsum('de,aec->dca', gi, X1) - np.einsum('de,eca->dca', gi, X1))
    return (-np.einsum('ac,cab->b', xup, T1) - np.einsum('ac,dca,db->b', gi, C, Tv) - np.einsum('ac,dcb,ad->b', gi, C, Tv))


def c1(chi, r0, th0, trip):
    K, par = parents(chi, r0, th0, N=6, height=True)
    f = [par[t] for t in trip]
    W3, m3 = sum(x[1] for x in f), sum(x[2] for x in f)
    G3 = T3.einstein3(K, *f, n=2)
    d0 = 6 * SE.divergence(K, G3, W3, m3)
    out = {}
    for lab in ("second.py G''", "third.py G''"):
        terms = [d0]
        for i in range(3):
            j, k = [q for q in range(3) if q != i]
            if lab.startswith("second"):
                T = SE.einstein2(K, SE.Field(K, *f[j]), SE.Field(K, *f[k]))
            else:
                T = T3.einstein2(K, f[j], f[k], n=2)
            terms.append(2 * div_var(K, f[i][0], f[i][1], f[i][2], T, f[j][1] + f[k][1], f[j][2] + f[k][2]))
        tot = sum(terms)
        out[lab] = (np.abs(tot).max() / max(np.abs(t).max() for t in terms), np.abs(d0).max())
    return out


def c2(chi, r0, th0, seed=5):
    rng = np.random.default_rng(seed)
    K = KN.Kerr(chi, r0, th0, 4, height=True)
    modes = [(0.41 - 0.13j, 1), (-0.2 - 0.07j, -3), (0.33 - 0.29j, 2)]
    hs = [rand_metric(K, rng) for _ in modes]
    comps = {1: hs[0], 2: hs[1], 4: hs[2], 3: rand_metric(K, rng), 7: rand_metric(K, rng)}   # some multi-slot parts too
    Ric, G, A, GI, Gam = T3._curvature(K, comps, [w for w, m in modes], [m for w, m in modes], 1, full=True)
    dG = np.stack([A.d(G, c, 0) for c in range(4)])                       # dG[c,a,b]
    G0, Gam0, GI0 = A.trunc(G, 0), A.trunc(Gam, 0), A.trunc(GI, 0)
    nab = dG - A.mul("dca,db->cab", Gam0, G0, 0) - A.mul("dcb,ad->cab", Gam0, G0, 0)
    div = A.mul("ac,cab->b", GI0, nab, 0)                                 # (4, nS)
    scale = np.abs(dG).reshape(4, 4, 4, A.nS, -1)[..., 0].max(axis=(0, 1, 2))
    return np.abs(div.reshape(4, A.nS, -1)[..., 0]).max(axis=0) / scale


if __name__ == "__main__":
    for chi, r0, th0 in [(CHI, 3.0, 1.0), (CHI, 7.0, 2.3), (CHI, 2.2 * np.exp(1j * np.radians(50)), 1.4), (0.0, 4.0, 0.8)]:
        for trip in [("U+", "U+", "U-"), ("U+", "B+", "B-"), ("B+", "B+", "U-"), ("U+", "B+", "U-")]:
            out = c1(chi, r0, th0, trip)
            print("c1 chi=%.6f r=%s th=%.2f %s%s%s: " % (chi, np.round(r0, 3), th0, *trip)
                  + "  ".join("%s %.1e (|6 D.G'''| %.2e)" % (k, v[0], v[1]) for k, v in out.items()), flush=True)
    for chi, r0, th0 in [(CHI, 3.0, 1.0), (CHI, 5.0 * np.exp(1j * np.radians(88)), 2.0)]:
        print("c2 chi=%.6f r=%s: max|Div|/|dG| per e-component S=0..7:" % (chi, np.round(r0, 3)),
              " ".join("%.1e" % v for v in c2(chi, r0, th0)))
