'Second- and third-order Einstein forms on Kerr (signature +---, scoping kerr_np/jets conventions).'
from itertools import permutations
import numpy as np
import jets as J
import teuk as TK


def _Z(K):
    return J.Jet.const(0.0, K.N)


def _nz(x):
    return np.any(x.c)


class F:
    """Precomputed pieces of a mode metric."""

    def __init__(self, K, h, W, m):
        self.K, self.h, self.W, self.m = K, h, W, m
        gi = K.gi
        Z = _Z(K)
        d = K.cov1(h, W, m)                                     # d[c][a][b] = D_c h_ab
        self.Kl = [[[(d[b][dd][c] + d[c][dd][b] - d[dd][b][c]) * 0.5 for c in range(4)] for b in range(4)] for dd in range(4)]
        self.mix = [[sum((gi[a][c] * h[c][b] for c in range(4) if _nz(gi[a][c])), Z) for b in range(4)] for a in range(4)]   # h^a_b
        self.up = [[sum((self.mix[a][c] * gi[c][b] for c in range(4) if _nz(gi[c][b])), Z) for b in range(4)] for a in range(4)]  # h^ab
        self.C1 = [[[sum((gi[a][dd] * self.Kl[dd][b][c] for dd in range(4) if _nz(gi[a][dd])), Z) for c in range(4)] for b in range(4)] for a in range(4)]


def _C2(K, x, y):
    Z = _Z(K)
    return [[[-sum((x.up[a][dd] * y.Kl[dd][b][c] for dd in range(4) if _nz(x.up[a][dd])), Z) for c in range(4)] for b in range(4)] for a in range(4)]


def _C3(K, x, y, z):
    Z = _Z(K)
    # P^{ad} = x^a_e y^{ed}
    P = [[sum((x.mix[a][e] * y.up[e][dd] for e in range(4) if _nz(x.mix[a][e])), Z) for dd in range(4)] for a in range(4)]
    return [[[sum((P[a][dd] * z.Kl[dd][b][c] for dd in range(4) if _nz(P[a][dd])), Z) for c in range(4)] for b in range(4)] for a in range(4)]


def _div_terms(K, C, W, m):
    """D_a C^a_bd - D_d C^a_ab for a (1,2) mode tensor C with mode numbers (W, m)."""
    G = K.Gam
    Z = _Z(K)
    V = [sum((C[a][a][b] for a in range(4)), Z) for b in range(4)]
    out = [[Z] * 4 for _ in range(4)]
    for b in range(4):
        for dd in range(4):
            acc = Z
            for a in range(4):
                acc = acc + K._pd(C[a][b][dd], a, W, m)
                for e in range(4):
                    if _nz(G[a][a][e]):
                        acc = acc + G[a][a][e] * C[e][b][dd]
                    if _nz(G[e][a][b]):
                        acc = acc - G[e][a][b] * C[a][e][dd]
                    if _nz(G[e][a][dd]):
                        acc = acc - G[e][a][dd] * C[a][b][e]
            acc = acc - K._pd(V[b], dd, W, m)
            for e in range(4):
                if _nz(G[e][dd][b]):
                    acc = acc + G[e][dd][b] * V[e]
            out[b][dd] = acc
    return out


def _quad_terms(K, A, B):
    """C_A^a_ae C_B^e_bd - C_A^a_de C_B^e_ab."""
    Z = _Z(K)
    VA = [sum((A[a][a][e] for a in range(4)), Z) for e in range(4)]
    out = [[Z] * 4 for _ in range(4)]
    for b in range(4):
        for dd in range(4):
            acc = Z
            for e in range(4):
                acc = acc + VA[e] * B[e][b][dd]
                for a in range(4):
                    acc = acc - A[a][dd][e] * B[e][a][b]
            out[b][dd] = acc
    return out


def _sym(T):
    return [[(T[a][b] + T[b][a]) * 0.5 for b in range(4)] for a in range(4)]


def _add(T, U, s=1.0):
    return [[T[a][b] + U[a][b] * s for b in range(4)] for a in range(4)]


def ricci2(K, x, y):
    W, m = x.W + y.W, x.m + y.m
    Z = _Z(K)
    R = [[Z] * 4 for _ in range(4)]
    for (p, q) in [(x, y), (y, x)]:
        R = _add(R, _div_terms(K, _C2(K, p, q), W, m), 0.5)
    R = _add(R, _quad_terms(K, x.C1, y.C1), 0.5)
    R = _add(R, _quad_terms(K, y.C1, x.C1), 0.5)
    return _sym(R)


def ricci3(K, a, b, c):
    W, m = a.W + b.W + c.W, a.m + b.m + c.m
    Z = _Z(K)
    R = [[Z] * 4 for _ in range(4)]
    seen = {}
    for perm in permutations((a, b, c)):
        key = tuple(id(f) for f in perm)
        seen[key] = (perm, seen.get(key, (perm, 0))[1] + 1)
    for perm, mult in seen.values():
        x, y, z = perm
        w = mult / 6.0
        C2 = _C2(K, x, y)
        R = _add(R, _div_terms(K, _C3(K, x, y, z), W, m), w)
        R = _add(R, _quad_terms(K, z.C1, C2), w)
        R = _add(R, _quad_terms(K, C2, z.C1), w)
    return _sym(R)


def _tr(K, T):
    gi = K.gi
    return sum((gi[a][b] * T[a][b] for a in range(4) for b in range(4) if _nz(gi[a][b])), _Z(K))


def _contr(K, x, T):
    """x^{cd} T_cd."""
    return sum((x.up[c][d] * T[c][d] for c in range(4) for d in range(4) if _nz(x.up[c][d])), _Z(K))


def ricci1(K, x):
    if getattr(x, "_R1", None) is None:
        x._R1, _ = TK.lin_ricci_jets(K, x.h, x.W, x.m)
    return x._R1


def einstein2(K, x, y, vac=(True, True)):
    """Full symmetric G''[x,y]; vac flags allow skipping R1 of vacuum factors."""
    g = K.g
    R2 = ricci2(K, x, y)
    G = [[R2[a][b] - 0.5 * g[a][b] * _tr(K, R2) for b in range(4)] for a in range(4)]
    for (p, q, vq) in [(x, y, vac[1]), (y, x, vac[0])]:
        if vq:
            continue
        R1q = ricci1(K, q)
        trq = _tr(K, R1q)
        cq = _contr(K, p, R1q)
        G = [[G[a][b] - 0.25 * p.h[a][b] * trq + 0.25 * g[a][b] * cq for b in range(4)] for a in range(4)]
    return G


def einstein3(K, a, b, c):
    """G'''[a,b,c] for vacuum a, b, c."""
    g = K.g
    R3 = ricci3(K, a, b, c)
    G = [[R3[i][j] - 0.5 * g[i][j] * _tr(K, R3) for j in range(4)] for i in range(4)]
    cache = K.__dict__.setdefault("_r2cache", {})
    for (x, y, z) in [(a, b, c), (b, c, a), (c, a, b)]:
        key = tuple(sorted((id(y), id(z))))
        if key not in cache:
            cache[key] = ricci2(K, y, z)
        R2 = cache[key]
        cx = _contr(K, x, R2)
        tr2 = _tr(K, R2)
        G = [[G[i][j] + (1.0 / 6) * g[i][j] * cx - (1.0 / 6) * x.h[i][j] * tr2 for j in range(4)] for i in range(4)]
    return G
