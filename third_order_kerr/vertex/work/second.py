'Second-order Ricci/Einstein tensor (Wald 4.4.51) as a symmetric bilinear form of two mode metrics, with jets.'
import numpy as np
import jets as J


def _zero(K):
    return J.Jet.const(0.0, K.N)


class Field:
    """Precomputed pieces of a mode metric h (lower indices) with mode numbers (W, m)."""

    def __init__(self, K, h, W, m):
        self.K, self.h, self.W, self.m = K, h, W, m
        gi = K.gi
        nz = lambda x: not K._iszero(x)
        Z = _zero(K)
        self.d = K.cov1(h, W, m)                    # d[c][a][b] = D_c h_ab
        self.dd = K.cov2(self.d, W, m)              # dd[d][c][a][b] = D_d D_c h_ab
        # raised: hup[a][b] = h^ab, hmix[a][b] = h^a_b
        self.hmix = [[sum((gi[a][c] * h[c][b] for c in range(4) if nz(gi[a][c])), Z) for b in range(4)] for a in range(4)]
        self.hup = [[sum((self.hmix[a][c] * gi[c][b] for c in range(4) if nz(gi[c][b])), Z) for b in range(4)] for a in range(4)]
        self.tr = sum((gi[a][b] * h[a][b] for a in range(4) for b in range(4) if nz(gi[a][b])), Z)
        d = self.d
        # D_c (trace) and D^c (trace)
        self.dtr = [sum((gi[a][b] * d[c][a][b] for a in range(4) for b in range(4) if nz(gi[a][b])), Z) for c in range(4)]
        self.dtr_up = [sum((gi[c][e] * self.dtr[e] for e in range(4) if nz(gi[c][e])), Z) for c in range(4)]
        # div_up^c = D_d h^dc = g^df g^ce D_d h_fe
        div_lo = [sum((gi[dd][f] * d[dd][f][e] for dd in range(4) for f in range(4) if nz(gi[dd][f])), Z) for e in range(4)]
        self.div_up = [sum((gi[c][e] * div_lo[e] for e in range(4) if nz(gi[c][e])), Z) for c in range(4)]
        # D^d h^c_b = g^de g^cf D_e h_fb  -> dmix_up[d][c][b]
        t = [[[sum((gi[c][f] * d[e][f][b] for f in range(4) if nz(gi[c][f])), Z) for b in range(4)] for c in range(4)] for e in range(4)]
        self.dmix_up = [[[sum((gi[dd][e] * t[e][c][b] for e in range(4) if nz(gi[dd][e])), Z) for b in range(4)] for c in range(4)] for dd in range(4)]
        # D_b h^cd (both tensor indices up) -> dup[b][c][d]
        self.dup = [[[sum((gi[c][e] * gi[dd][f] * d[b][e][f] for e in range(4) for f in range(4)
                           if nz(gi[c][e]) and nz(gi[dd][f])), Z) for dd in range(4)] for c in range(4)] for b in range(4)]


def _ordered(K, F, G):
    """Terms of R2 with the first factor from F and the second from G (no symmetrization)."""
    Z = _zero(K)
    hu, dG, ddG = F.hup, G.d, G.dd
    R = [[Z] * 4 for _ in range(4)]
    for a in range(4):
        for b in range(a, 4):
            acc = Z
            for c in range(4):
                for d in range(4):
                    x = hu[c][d]
                    if not K._iszero(x):
                        # T1 + T2 + second half of T5
                        acc = acc + x * (0.5 * ddG[a][b][c][d] - 0.5 * (ddG[c][a][b][d] + ddG[c][b][a][d]) + 0.5 * ddG[c][d][a][b])
                    # T3
                    acc = acc + 0.25 * F.d[a][c][d] * G.dup[b][c][d]
                    # T4 : (D^d h^c_b)(D_d k_ca - D_c k_da), symmetrize in (a,b) explicitly
                    acc = acc + 0.25 * (F.dmix_up[d][c][b] * (dG[d][c][a] - dG[c][d][a])
                                        + F.dmix_up[d][c][a] * (dG[d][c][b] - dG[c][d][b]))
            for c in range(4):
                # first half of T5, T6, T7
                acc = acc + 0.5 * F.div_up[c] * dG[c][a][b] - 0.25 * F.dtr_up[c] * dG[c][a][b]
                acc = acc - 0.5 * (F.div_up[c] - 0.5 * F.dtr_up[c]) * (dG[a][b][c] + dG[b][a][c])
            R[a][b] = R[b][a] = acc
    return R


def ricci2(K, F, G):
    A = _ordered(K, F, G)
    B = _ordered(K, G, F)
    return [[0.5 * (A[a][b] + B[a][b]) for b in range(4)] for a in range(4)]


def einstein2(K, F, G):
    R = ricci2(K, F, G)
    gi, g = K.gi, K.g
    trR = sum((gi[a][b] * R[a][b] for a in range(4) for b in range(4) if not K._iszero(gi[a][b])), _zero(K))
    return [[R[a][b] - 0.5 * g[a][b] * trR for b in range(4)] for a in range(4)]


def divergence(K, S, W, m):
    """g^ac D_c S_ab at the point (values)."""
    T = K.cov1(S, W, m)
    gi = np.array([[x.val for x in row] for row in K.gi])
    Tv = np.array([[[x.val for x in r2] for r2 in r1] for r1 in T])
    return np.einsum('ac,cab->b', gi, Tv)
