"Forms built only from scoping code (independent of third.py): G'[h] (teuk.einstein1_jets) and the GENERAL bilinear\nG''[h,k] = R''[h,k] - g0 trR''/2 + g0 (h^cd R'[k]_cd + k^cd R'[h]_cd)/4 - (h trR'[k] + k trR'[h])/4,\nR'' = second.ricci2 (Wald 4.4.51, any arguments), R' = teuk.lin_ricci_jets.  Also Lie derivatives of mode tensors."
import numpy as np
import jets as J
import second as SE
import teuk as TK


def _Z(K):
    return J.Jet.const(0.0, K.N)


def _nz(x):
    return np.any(x.c)


def einstein1(K, f):
    h, W, m = f
    return TK.einstein1_jets(K, h, W, m)[0]


def _raise2(K, h):
    gi = K.gi
    Z = _Z(K)
    mix = [[sum((gi[a][c] * h[c][b] for c in range(4) if _nz(gi[a][c])), Z) for b in range(4)] for a in range(4)]
    return [[sum((mix[a][c] * gi[c][b] for c in range(4) if _nz(gi[c][b])), Z) for b in range(4)] for a in range(4)]


def _tr(K, T):
    return sum((K.gi[a][b] * T[a][b] for a in range(4) for b in range(4) if _nz(K.gi[a][b])), _Z(K))


def einstein2(K, f1, f2):
    (h, W1, m1), (k, W2, m2) = f1, f2
    R2 = SE.ricci2(K, SE.Field(K, h, W1, m1), SE.Field(K, k, W2, m2))
    R1h = TK.lin_ricci_jets(K, h, W1, m1)[0]
    R1k = TK.lin_ricci_jets(K, k, W2, m2)[0]
    hu, ku = _raise2(K, h), _raise2(K, k)
    Z = _Z(K)
    hR = sum((hu[c][d] * R1k[c][d] for c in range(4) for d in range(4)), Z)
    kR = sum((ku[c][d] * R1h[c][d] for c in range(4) for d in range(4)), Z)
    t2, t1h, t1k = _tr(K, R2), _tr(K, R1h), _tr(K, R1k)
    g = K.g
    return [[R2[a][b] - 0.5 * g[a][b] * t2 + 0.25 * g[a][b] * (hR + kR) - 0.25 * (h[a][b] * t1k + k[a][b] * t1h)
             for b in range(4)] for a in range(4)]


def lie(K, xi, Wx, mx, T, WT, mT):
    """(L_xi T)_ab = xi^c d_c T_ab + T_cb d_a xi^c + T_ac d_b xi^c for mode fields; result mode (Wx+WT, mx+mT)."""
    Z = _Z(K)
    out = [[Z] * 4 for _ in range(4)]
    dxi = [[K._pd(xi[c], a, Wx, mx) for c in range(4)] for a in range(4)]   # dxi[a][c] = d_a xi^c
    for a in range(4):
        for b in range(a, 4):
            acc = Z
            for c in range(4):
                acc = acc + xi[c] * K._pd(T[a][b], c, WT, mT) + T[c][b] * dxi[a][c] + T[a][c] * dxi[b][c]
            out[a][b] = out[b][a] = acc
    return out


def add(*terms):
    """Sum of (coefficient, 4x4 jets) terms."""
    c0, T0 = terms[0]
    out = [[T0[a][b] * c0 for b in range(4)] for a in range(4)]
    for c, T in terms[1:]:
        out = [[out[a][b] + T[a][b] * c for b in range(4)] for a in range(4)]
    return out
