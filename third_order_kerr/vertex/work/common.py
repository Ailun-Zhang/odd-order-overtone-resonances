'Shared helpers for the vertex checks: parents at chi = 0.692085 / 0, random mode metrics, comparisons.'
import json
import time
from pathlib import Path
import numpy as np
import jets as J
import kerr_np as KN
import parents as PA
import modes as M

DATA = Path(__file__).resolve().parents[1] / "data"
CHI = 0.692085
_MD = {}


def mode(chi=CHI):
    """(2,2,0) parents, unit normalization (scoping): cU, cB from parents_chi0692.json, or computed at chi = 0."""
    if chi in _MD:
        return _MD[chi]
    if chi > 0:
        d = json.load(open(DATA / "parents_chi0692.json"))["0"]
        md = PA.Mode(chi, complex(*d["w"]))
        md.cU, md.cB = complex(*d["cU"]), complex(*d["cB"])
    else:
        from t_chi0 import normalize
        w, A0, ls0, b0 = M.qnm(0.0, 2, 2, 0, -2, 0.37 - 0.09j)
        md = PA.Mode(0.0, w)
        normalize(md, 0.0)
    _MD[chi] = md
    return md


def parents(chi, r0, th0, N=6, height=True):
    md = mode(chi)
    K = KN.Kerr(chi, r0, th0, N, height=height)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=height)
    return K, PA.four(md, K, Kc)


def rand_metric(K, rng, scale=1.0):
    """Random symmetric 4x4 jets (all orders filled) - a generic non-vacuum mode metric."""
    N = K.N
    h = [[None] * 4 for _ in range(4)]
    for a in range(4):
        for b in range(a, 4):
            c = (rng.standard_normal((N + 1, N + 1)) + 1j * rng.standard_normal((N + 1, N + 1))) * scale
            i, j = np.indices(c.shape)
            c[i + j > N] = 0
            h[a][b] = h[b][a] = J.Jet(c, N)
    return h


def coeff_array(T, n):
    """4x4 jets -> (4,4,nc) coefficients to order n."""
    I = np.array([i for d in range(n + 1) for i in range(d, -1, -1)])
    Jj = np.array([d - i for d in range(n + 1) for i in range(d, -1, -1)])
    return np.array([[T[a][b].c[I, Jj] for b in range(4)] for a in range(4)])


def rel(A, B):
    A, B = np.asarray(A), np.asarray(B)
    return np.abs(A - B).max() / max(np.abs(A).max(), np.abs(B).max(), 1e-300)
