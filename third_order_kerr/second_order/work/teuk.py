"""Teukolsky s=-2 equation pieces with jets (Kinnersley, (+,-,-,-), Teukolsky 1973 Eqs. 2.14, 2.15, 4.7)."""
import numpy as np
import jets as J


def _Z(K):
    return J.Jet.const(0.0, K.N)


def lin_ricci_jets(K, h, W, m):
    T = K.cov1(h, W, m)
    U = K.cov2(T, W, m)
    gi = K.gi
    Z = _Z(K)
    R = [[Z] * 4 for _ in range(4)]
    for a in range(4):
        for b in range(a, 4):
            acc = Z
            for c in range(4):
                for d in range(4):
                    if K._iszero(gi[c][d]):
                        continue
                    acc = acc + gi[c][d] * (U[d][a][b][c] + U[d][b][a][c] - U[d][c][a][b] - U[a][b][c][d])
            R[a][b] = R[b][a] = 0.5 * acc
    return R, U


def einstein1_jets(K, h, W, m):
    R, U = lin_ricci_jets(K, h, W, m)
    gi, g = K.gi, K.g
    Z = _Z(K)
    trR = sum((gi[a][b] * R[a][b] for a in range(4) for b in range(4) if not K._iszero(gi[a][b])), Z)
    # h^cd R_cd term: g^{ab} -> g^{ab} - h^{ab}; background R_cd = 0, so delta R = g^cd dR_cd only
    return [[R[a][b] - 0.5 * g[a][b] * trR for b in range(4)] for a in range(4)], U


def contract_vec(T, v1, v2):
    Z = J.Jet.const(0.0, v1[0].N)
    return sum((T[a][b] * v1[a] * v2[b] for a in range(4) for b in range(4)), Z)


def psi4_jet(K, h, W, m, U=None):
    """Teukolsky psi4 = -dR_abcd n^a mb^b n^c mb^d (the h*Riemann terms vanish for this contraction)."""
    if U is None:
        T = K.cov1(h, W, m)
        U = K.cov2(T, W, m)
    n, mb = K.n_u, K.mb_u
    Z = _Z(K)
    acc = Z
    # dR_abcd n^a mb^b n^c mb^d with dR = 1/2[U(cbad) - U(cabd) - U(dbac) + U(dabc)]
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    co = n[a] * mb[b] * n[c] * mb[d]
                    if not np.any(co.c):
                        continue
                    acc = acc + co * 0.5 * (U[c][b][a][d] - U[c][a][b][d] - U[d][b][a][c] + U[d][a][b][c])
    return -1.0 * acc


def O4_np(K, psi4, W, m):
    al, be, pi, tau, mu, ga, rho = K.alpha, K.beta, K.pi, K.tau, K.mu, K.gamma, K.rho
    ab_, bb, taub, mub, gab = K.cc['alpha'], K.cc['beta'], K.cc['tau'], K.cc['mu'], K.cc['gamma']
    D = lambda F: K.D(F, W, m)
    Dn = lambda F: K.Dn(F, W, m)
    d = lambda F: K.delta(F, W, m)
    db = lambda F: K.deltab(F, W, m)
    X = D(psi4) - rho * psi4                                 # (D + 4 eps - rho), eps = 0
    t1 = Dn(X) + (3 * ga - gab + 4 * mu + mub) * X
    Y = d(psi4) + (-tau + 4 * be) * psi4
    t2 = db(Y) + (-taub + bb + 3 * al + 4 * pi) * Y
    return t1 - t2 - 3 * K.psi2 * psi4


def T4_np(K, T, W, m):
    """Teukolsky 1973 Eq. (2.15): source of the psi4 equation, from T_ab jets with mode (W, m)."""
    al, be, pi, tau, mu, ga = K.alpha, K.beta, K.pi, K.tau, K.mu, K.gamma
    bb, taub, mub, gab = K.cc['beta'], K.cc['tau'], K.cc['mu'], K.cc['gamma']
    Dn = lambda F: K.Dn(F, W, m)
    db = lambda F: K.deltab(F, W, m)
    n, mb = K.n_u, K.mb_u
    Tnm = contract_vec(T, n, mb)
    Tmm = contract_vec(T, mb, mb)
    Tnn = contract_vec(T, n, n)
    A1 = db(Tnm) + (-2 * taub + 2 * al) * Tnm
    A2 = Dn(Tmm) + (2 * ga - 2 * gab + mub) * Tmm
    A = A1 - A2
    B1 = Dn(Tnm) + (2 * ga + 2 * mub) * Tnm
    B2 = db(Tnn) + (-taub + 2 * bb + 2 * al) * Tnn
    B = B1 - B2
    out1 = Dn(A) + (3 * ga - gab + 4 * mu + mub) * A
    out2 = db(B) + (-taub + bb + 3 * al + 4 * pi) * B
    return out1 + out2


def master(K, psi, W, m, s=-2, Mass=1.0):
    """Teukolsky (1973) Eq. (4.7) operator in BL coordinates acting on a mode jet psi (phase factor implicit)."""
    a = K.a
    r, Sig, Del, sn, cs = K.r, K.Sig, K.Del, K.sin, K.cos
    dt = -1j * W
    dp = 1j * m
    t1 = ((r * r + a * a) ** 2 / Del - (a * a) * sn * sn) * (dt * dt) * psi
    t2 = (4 * Mass * a * r / Del) * (dt * dp) * psi
    t3 = (a * a / Del - 1 / (sn * sn)) * (dp * dp) * psi
    t4 = (Del ** (s + 1) * psi.dr()).dr() * (Del ** (-s))
    t5 = (sn * psi.dth()).dth() / sn
    t6 = 2 * s * (a * (r - Mass) / Del + 1j * cs / (sn * sn)) * dp * psi
    t7 = 2 * s * (Mass * (r * r - a * a) / Del - r - 1j * a * cs) * dt * psi
    t8 = (s * s * (cs / sn) ** 2 - s) * psi
    return t1 + t2 + t3 - t4 - t5 - t6 - t7 + t8
