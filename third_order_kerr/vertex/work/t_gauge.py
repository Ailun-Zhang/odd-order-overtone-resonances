"(a') Pure-gauge families g(l) = exp(l1 L1) exp(l2 L2) exp(l3 L3) g0 with three complex-frequency mode vector fields"

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
import jets as J
import kerr_np as KN
import third as T3
import indep as ID
from common import coeff_array

MODES = [(0.5291226055 - 0.0810868855j, 2), (-0.5291226055 - 0.0810868855j, -2), (0.5174454193 - 0.2451717181j, 1)]


def vec_field(K, rng):
    r, th = K.r, K.th
    fr = [J.Jet.const(1.0, K.N), 1 / r, r / (r + 2)]
    gt = [J.Jet.const(1.0, K.N), J.cos(th), J.sin(th) * J.cos(th)]
    out = []
    for c in range(4):
        acc = J.Jet.const(0.0, K.N)
        for f in fr:
            for g in gt:
                acc = acc + (0.3 * (rng.standard_normal() + 1j * rng.standard_normal())) * f * g
        out.append(acc)
    return out


def resid(terms, n=2):
    arrs = [c * coeff_array(T, n) for c, T in terms]
    return np.abs(sum(arrs)).max() / max(np.abs(x).max() for x in arrs)


def run(chi, r0, th0, height, N=7, seed=3):
    rng = np.random.default_rng(seed)
    K = KN.Kerr(chi, r0, th0, N, height=height)
    xi = [vec_field(K, rng) for _ in range(3)]
    W = [w for w, m in MODES]
    m = [mm for w, mm in MODES]
    g0 = K.g
    L = lambda i, T, WT, mT: ID.lie(K, xi[i], W[i], m[i], T, WT, mT)
    g1 = {i: (L(i, g0, 0.0, 0), W[i], m[i]) for i in range(3)}
    g2 = {}
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        g2[(i, j)] = (L(i, g1[j][0], W[j], m[j]), W[i] + W[j], m[i] + m[j])
    g123 = (L(0, g2[(1, 2)][0], W[1] + W[2], m[1] + m[2]), sum(W), sum(m))
    L11 = (L(0, g1[0][0], W[0], m[0]), 2 * W[0], 2 * m[0])
    L111 = (L(0, L11[0], 2 * W[0], 2 * m[0]), 3 * W[0], 3 * m[0])
    half = ([[x * 0.5 for x in row] for row in L11[0]], L11[1], L11[2])
    sixth = ([[x * (1 / 6) for x in row] for row in L111[0]], L111[1], L111[2])
    out = {}
    for lab, E1, E2 in [("A", ID.einstein1, ID.einstein2), ("B", T3.einstein1, T3.einstein2)]:
        res = {}
        for (i, j) in g2:
            res["(%d%d)" % (i + 1, j + 1)] = resid([(1, E1(K, g2[(i, j)])), (2, E2(K, g1[i], g1[j]))])
        G3 = T3.einstein3(K, g1[0], g1[1], g1[2])
        res["(123)"] = resid([(1, E1(K, g123)), (2, E2(K, g1[0], g2[(1, 2)])), (2, E2(K, g1[1], g2[(0, 2)])),
                              (2, E2(K, g1[2], g2[(0, 1)])), (6, G3)])
        G3d = T3.einstein3(K, g1[0], g1[0], g1[0])
        res["(111)"] = resid([(1, E1(K, sixth)), (2, E2(K, g1[0], half)), (1, G3d)])
        out[lab] = res
    # C: full algebra metric
    Gs = T3.einstein_coeffs(K, [g1[0], g1[1], g1[2]], extra={3: g2[(0, 1)][0], 5: g2[(0, 2)][0], 6: g2[(1, 2)][0],
                                                            7: g123[0]}, n=2)
    scale = max(np.abs(coeff_array(T3.einstein3(K, g1[0], g1[1], g1[2], n=2), 2)).max() * 6,
                np.abs(coeff_array(T3.einstein1(K, g123, n=2), 2)).max())
    out["C"] = {"S=%d" % S: np.abs(coeff_array(Gs[S], 2)).max() / scale for S in range(1, 8)}
    return out


if __name__ == "__main__":
    for chi, r0, th0 in [(0.692085, 3.1, 1.2), (0.692085, 2.4 * np.exp(1j * np.radians(50)), 0.7),
                         (0.692085, 12.0 * np.exp(1j * np.radians(88)), 2.2), (0.0, 4.0, 1.0)]:
        for height in (False, True):
            out = run(chi, r0, th0, height)
            for lab, res in out.items():
                print("chi=%.6f r=%s th=%.2f height=%d %s: " % (chi, np.round(r0, 3), th0, height, lab)
                      + " ".join("%s %.1e" % kv for kv in res.items()), flush=True)
