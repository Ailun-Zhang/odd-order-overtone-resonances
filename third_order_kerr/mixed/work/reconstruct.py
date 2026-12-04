"""CCK/Wald metric reconstruction in the outgoing radiation gauge (h_ab n^b = 0, h = 0), Kinnersley tetrad,
signature (+,-,-,-).  Returns the complex piece S^dag Psi (the full real metric adds its complex conjugate).

ORG formula, Keidl, Shah, Friedman, Kim, Price, PRD 82, 124012 (2010), Eq. (32), signature (+,-,-,-),
Psi solving the s=+2 (psi0) Teukolsky equation:
 h_ab = rho^-4 { n_a n_b (db - 3 al - bb + 5 pi)(db - 4 al + pi)
               + mb_a mb_b (Dn + 5 mu - 3 ga + gab)(Dn + mu - 4 ga)
               - n_(a mb_b) [ (db - 3 al + bb + 5 pi + taub)(Dn + mu - 4 ga)
                            + (Dn + 5 mu - mub - 3 ga - gab)(db - 4 al + pi) ] } Psi + c.c.
with psi0 = (1/8)[L^4 conj(Psi) + 12 M d_t Psi] and rho^-4 psi4 = (1/32) Delta^2 Dt^4 Delta^2 conj(Psi).
"""
import jets as J


def org_metric(K, Psi, W, m):
    al, be, pi, tau, mu, ga, rho = K.alpha, K.beta, K.pi, K.tau, K.mu, K.gamma, K.rho
    ab, bb, taub, mub, gab = K.cc['alpha'], K.cc['beta'], K.cc['tau'], K.cc['mu'], K.cc['gamma']
    db = lambda F: K.deltab(F, W, m)
    Dn = lambda F: K.Dn(F, W, m)
    # inner pieces
    P1 = db(Psi) + (-4 * al + pi) * Psi                       # (db - 4al + pi) Psi
    P2 = Dn(Psi) + (mu - 4 * ga) * Psi                        # (Dn + mu - 4ga) Psi
    Hnn = db(P1) + (-3 * al - bb + 5 * pi) * P1
    Hmm = Dn(P2) + (5 * mu - 3 * ga + gab) * P2
    Hnm = (db(P2) + (-3 * al + bb + 5 * pi + taub) * P2) + (Dn(P1) + (5 * mu - mub - 3 * ga - gab) * P1)
    pref = rho ** -4
    n, mbv = K.n_d, K.mb_d
    Z = J.Jet.const(0.0, K.N)
    h = [[Z] * 4 for _ in range(4)]
    for A in range(4):
        for B in range(A, 4):
            v = n[A] * n[B] * Hnn + mbv[A] * mbv[B] * Hmm - 0.5 * (n[A] * mbv[B] + mbv[A] * n[B]) * Hnm
            h[A][B] = h[B][A] = pref * v
    return h
