"Pointwise coefficients of the linearized Einstein operator G'[h] acting on h.n = 0 metrics written in Kinnersley\ntetrad components (signature +---, M=1, mode e^{-iWt+im phi}, height factor exp(iW h(r)) removed, scoping conventions)."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
import jets as J
import kerr_np as KN
import teuk as TK

MONO = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)]
COMPS = ["ll", "lm", "lmb", "mm", "mbmb", "mmb"]
# general 10-component set: name, spin weight, horizon power p (u ~ Delta^-p), dual structure
COMPS10 = ["ll", "ln", "nn", "lm", "lmb", "nm", "nmb", "mm", "mbmb", "mmb"]
SPIN10 = [0, 0, 0, 1, -1, 1, -1, 2, -2, 0]
PH10 = [2, 0, -2, 1, 1, -1, -1, 0, 0, 0]


def structures(K):
    n, m, mb = K.n_d, K.m_d, K.mb_d
    Z = J.Jet.const(0.0, K.N)
    def outer(u, v, s=1.0):
        return [[(u[a] * v[b] + v[a] * u[b]) * (0.5 * s) for b in range(4)] for a in range(4)]
    E = {}
    E["ll"] = outer(n, n)
    E["lm"] = outer(n, mb, -2.0)
    E["lmb"] = outer(n, m, -2.0)
    E["mm"] = outer(mb, mb)
    E["mbmb"] = outer(m, m)
    E["mmb"] = outer(m, mb, 2.0)
    l = K.l_d
    E["ln"] = outer(n, l, 2.0)
    E["nn"] = outer(l, l)
    E["nm"] = outer(l, mb, -2.0)
    E["nmb"] = outer(l, m, -2.0)
    return E


def node_coeffs(chi, r0, th0, W, m, conj=False, comps=None):
    """C[d, k, a, b] at the node, using N=2 jets (exact for the value of a second-order operator)."""
    comps = COMPS if comps is None else comps
    K = KN.Kerr(chi, r0, th0, 2, conj=conj, height=True)
    E = structures(K)
    C = np.zeros((6, len(comps), 4, 4), complex)
    for k, name in enumerate(comps):
        for d, (i, j) in enumerate(MONO):
            c = np.zeros((3, 3), complex)
            c[i, j] = 1.0
            f = J.Jet(c, 2)
            h = [[E[name][a][b] * f for b in range(4)] for a in range(4)]
            G, _ = TK.einstein1_jets(K, h, W, m)
            C[d, k] = np.array([[G[a][b].val for b in range(4)] for a in range(4)])
    return C


def check(chi=0.692085, r0=3.7 + 0.4j, th0=1.1, W=-0.16j, m=0, N=4, seed=1):
    import time
    rng = np.random.default_rng(seed)
    t0 = time.time()
    C = node_coeffs(chi, r0, th0, W, m)
    t1 = time.time()
    K = KN.Kerr(chi, r0, th0, N, height=True)
    E = structures(K)
    us = []
    h = [[J.Jet.const(0.0, N)] * 4 for _ in range(4)]
    for k, name in enumerate(COMPS):
        c = rng.normal(size=(N + 1, N + 1)) + 1j * rng.normal(size=(N + 1, N + 1))
        u = J.Jet(c, N)
        u = J.Jet(u._mask(u.c.copy()), N)
        us.append(u)
        h = [[h[a][b] + E[name][a][b] * u for b in range(4)] for a in range(4)]
    G, _ = TK.einstein1_jets(K, h, W, m)
    direct = np.array([[G[a][b].val for b in range(4)] for a in range(4)])
    pred = np.zeros((4, 4), complex)
    for k in range(6):
        for d, (i, j) in enumerate(MONO):
            pred += C[d, k] * us[k].c[i, j]
    # tetrad check of structures
    l, n, mm, mb = [np.array([x.val for x in v]) for v in (K.l_u, K.n_u, K.m_u, K.mb_u)]
    vecs = {"l": l, "n": n, "m": mm, "mb": mb}
    names = [("l", "l"), ("l", "m"), ("l", "mb"), ("m", "m"), ("mb", "mb"), ("m", "mb")]
    tet = np.zeros((6, 6), complex)
    for k, nm in enumerate(COMPS):
        Ev = np.array([[E[nm][a][b].val for b in range(4)] for a in range(4)])
        for q, (x, y) in enumerate(names):
            tet[k, q] = vecs[x] @ Ev @ vecs[y]
        # n-components must vanish
        assert np.allclose(Ev @ n, 0, atol=1e-13)
    print("coefficient extraction %.2fs; |direct-pred|/|direct| = %.2e" % (t1 - t0, np.abs(direct - pred).max() / np.abs(direct).max()))
    print("tetrad matrix (should be identity):\n", np.round(tet, 12))


if __name__ == "__main__":
    check()


def weyl_coeffs(chi, r0, th0, W, m, comps):
    """Coefficients of rho^-4 psi4[h] and rhob^-4 psi4bar[h] (psi4bar = psi4 with m <-> mb, conj-world tetrad):
    returns C4[d, k], C4b[d, k] with the same monomial convention as node_coeffs."""
    K = KN.Kerr(chi, r0, th0, 2, height=True)
    Kc = KN.Kerr(chi, r0, th0, 2, conj=True, height=True)
    E = structures(K)
    C4 = np.zeros((6, len(comps)), complex)
    C4b = np.zeros((6, len(comps)), complex)
    r4 = (K.rho ** -4).val
    r4b = (Kc.rho ** -4).val
    for k, name in enumerate(comps):
        for d, (i, j) in enumerate(MONO):
            c = np.zeros((3, 3), complex)
            c[i, j] = 1.0
            f = J.Jet(c, 2)
            h = [[E[name][a][b] * f for b in range(4)] for a in range(4)]
            C4[d, k] = TK.psi4_jet(K, h, W, m).val * r4
            C4b[d, k] = TK.psi4_jet(Kc, h, W, m).val * r4b
    return C4, C4b
