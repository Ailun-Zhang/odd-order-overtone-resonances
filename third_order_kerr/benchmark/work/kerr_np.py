'Kerr background in Boyer-Lindquist coordinates (t, r, theta, phi), signature (+,-,-,-), M = 1,\nKinnersley tetrad and NP spin coefficients, all as jets around a point (r0, th0).'
import numpy as np
import jets as J

SQ2 = np.sqrt(2.0)


class Kerr:
    def __init__(self, a, r0, th0, N=6, Mass=1.0, conj=False, height=False):
        """conj=True: 'barred world' (every explicit i -> -i: m <-> mb, rho -> rho-bar, ...) as ANALYTIC functions of r,
        so conjugate partner fields can be continued to complex r.  height=True: fields carry exp(i W h(r)),
        h = r + 2 log r, factored out (d_r -> d_r + i W h')."""
        self.a, self.N, self.M = a, N, Mass
        self.conj, self.height = conj, height
        I = -1j if conj else 1j
        r = J.Jet.var(r0, 0, N)
        th = J.Jet.var(th0, 1, N)
        self.r, self.th = r, th
        s, c = J.sin(th), J.cos(th)
        self.sin, self.cos = s, c
        Sig = r * r + (a * a) * c * c
        Del = r * r - 2 * Mass * r + a * a
        self.Sig, self.Del = Sig, Del
        Z = J.Jet.const(0.0, N)
        s2 = s * s
        g = [[Z] * 4 for _ in range(4)]
        g[0][0] = 1 - 2 * Mass * r / Sig
        g[0][3] = g[3][0] = 2 * Mass * a * r * s2 / Sig
        g[1][1] = -Sig / Del
        g[2][2] = -Sig
        g[3][3] = -((r * r + a * a) ** 2 - Del * (a * a) * s2) * s2 / Sig
        gi = [[Z] * 4 for _ in range(4)]
        gi[0][0] = ((r * r + a * a) ** 2 - Del * (a * a) * s2) / (Sig * Del)
        gi[0][3] = gi[3][0] = 2 * Mass * a * r / (Sig * Del)
        gi[1][1] = -Del / Sig
        gi[2][2] = -1 / Sig
        gi[3][3] = -(Del - (a * a) * s2) / (Sig * Del * s2)
        self.g, self.gi = g, gi
        # Christoffels Gamma^a_bc (background: d_t = d_phi = 0)
        dg = [[[self._pd(g[b][c], d) for d in range(4)] for c in range(4)] for b in range(4)]  # dg[b][c][d] = d_d g_bc
        Gam = [[[Z] * 4 for _ in range(4)] for _ in range(4)]
        for A in range(4):
            for b in range(4):
                for cc in range(b, 4):
                    acc = Z
                    for d in range(4):
                        if self._iszero(gi[A][d]):
                            continue
                        acc = acc + gi[A][d] * (dg[d][cc][b] + dg[d][b][cc] - dg[b][cc][d])
                    Gam[A][b][cc] = Gam[A][cc][b] = acc * 0.5
        self.Gam = Gam
        # Kinnersley tetrad (upper)
        rho_bar_inv = r + I * a * c          # = -1/conj(rho)
        self.l_u = [(r * r + a * a) / Del, J.Jet.const(1.0, N), Z, a / Del]
        self.n_u = [(r * r + a * a) / (2 * Sig), -Del / (2 * Sig), Z, J.Jet.const(a, N) / (2 * Sig)]
        pre = 1 / (SQ2 * rho_bar_inv)
        self.m_u = [I * a * s * pre, Z, pre, I / s * pre]
        preb = 1 / (SQ2 * (r - I * a * c))
        self.mb_u = [-I * a * s * preb, Z, preb, -I / s * preb]
        self.l_d = self.lower(self.l_u)
        self.n_d = self.lower(self.n_u)
        self.m_d = self.lower(self.m_u)
        self.mb_d = self.lower(self.mb_u)
        # spin coefficients (Teukolsky 1973, Eq. 4.5)
        rho = -1 / (r - I * a * c)
        rb = -1 / (r + I * a * c)
        self.rho, self.rhob = rho, rb
        beta = -rb * (c / s) / (2 * SQ2)
        betab = -rho * (c / s) / (2 * SQ2)
        pi = I * a * rho * rho * s / SQ2
        pib = -I * a * rb * rb * s / SQ2
        tau = -I * a * rho * rb * s / SQ2
        taub = I * a * rho * rb * s / SQ2
        mu = rho * rho * rb * Del * 0.5
        mub = rb * rb * rho * Del * 0.5
        gamma = mu + rho * rb * (r - Mass) * 0.5
        gammab = mub + rho * rb * (r - Mass) * 0.5
        alpha = pi - betab
        alphab = pib - beta
        self.beta, self.pi, self.tau, self.mu, self.gamma, self.alpha = beta, pi, tau, mu, gamma, alpha
        # analytic conjugates (needed off the real axis)
        self.cc = dict(beta=betab, pi=pib, tau=taub, mu=mub, gamma=gammab, alpha=alphab, rho=rb)
        self.psi2 = Mass * rho ** 3
        self.hp = (1 + 2 / r) if height else None

    @staticmethod
    def _iszero(x):
        return not np.any(x.c)

    def _pd(self, F, d, W=0.0, m=0):
        if d == 0:
            return F * (-1j * W)
        if d == 1:
            if self.height and W != 0:
                return F.dr() + (1j * W) * self.hp * F
            return F.dr()
        if d == 2:
            return F.dth()
        return F * (1j * m)

    def lower(self, v):
        return [sum((self.g[A][B] * v[B] for B in range(4) if not self._iszero(self.g[A][B])),
                    J.Jet.const(0.0, self.N)) for A in range(4)]

    def dot(self, u, v):
        return sum((self.g[A][B] * u[A] * v[B] for A in range(4) for B in range(4)
                    if not self._iszero(self.g[A][B])), J.Jet.const(0.0, self.N))

    # directional derivatives of mode fields
    def dirder(self, vec, F, W, m):
        out = J.Jet.const(0.0, self.N)
        for d in range(4):
            if self._iszero(vec[d]):
                continue
            out = out + vec[d] * self._pd(F, d, W, m)
        return out

    def D(self, F, W, m):
        return self.dirder(self.l_u, F, W, m)

    def Dn(self, F, W, m):
        return self.dirder(self.n_u, F, W, m)

    def delta(self, F, W, m):
        return self.dirder(self.m_u, F, W, m)

    def deltab(self, F, W, m):
        return self.dirder(self.mb_u, F, W, m)

    # covariant derivatives of mode tensors
    def cov1(self, h, W, m):
        """T[c][a][b] = nabla_c h_ab."""
        Z = J.Jet.const(0.0, self.N)
        T = [[[Z] * 4 for _ in range(4)] for _ in range(4)]
        G = self.Gam
        for cc in range(4):
            for A in range(4):
                for B in range(A, 4):
                    acc = self._pd(h[A][B], cc, W, m)
                    for d in range(4):
                        if not self._iszero(G[d][cc][A]):
                            acc = acc - G[d][cc][A] * h[d][B]
                        if not self._iszero(G[d][cc][B]):
                            acc = acc - G[d][cc][B] * h[A][d]
                    T[cc][A][B] = acc
                    T[cc][B][A] = acc
        return T

    def cov2(self, T, W, m):
        """U[d][c][a][b] = nabla_d nabla_c h_ab from T = cov1(h)."""
        Z = J.Jet.const(0.0, self.N)
        U = [[[[Z] * 4 for _ in range(4)] for _ in range(4)] for _ in range(4)]
        G = self.Gam
        for d in range(4):
            for cc in range(4):
                for A in range(4):
                    for B in range(A, 4):
                        acc = self._pd(T[cc][A][B], d, W, m)
                        for e in range(4):
                            if not self._iszero(G[e][d][cc]):
                                acc = acc - G[e][d][cc] * T[e][A][B]
                            if not self._iszero(G[e][d][A]):
                                acc = acc - G[e][d][A] * T[cc][e][B]
                            if not self._iszero(G[e][d][B]):
                                acc = acc - G[e][d][B] * T[cc][A][e]
                        U[d][cc][A][B] = acc
                        U[d][cc][B][A] = acc
        return U

    def riemann(self):
        """R^a_bcd (values at the point as complex numpy array)."""
        G = self.Gam
        R = np.zeros((4, 4, 4, 4), complex)
        for A in range(4):
            for b in range(4):
                for cc in range(4):
                    for d in range(4):
                        v = self._pd(G[A][d][b], cc).val - self._pd(G[A][cc][b], d).val
                        for e in range(4):
                            v += G[A][cc][e].val * G[e][d][b].val - G[A][d][e].val * G[e][cc][b].val
                        R[A, b, cc, d] = v
        return R


def vals(T):
    """Nested lists of jets -> numpy array of values."""
    if isinstance(T, J.Jet):
        return T.val
    return np.array([vals(x) for x in T])


def lin_ricci(K, h, W, m):
    T = K.cov1(h, W, m)
    U = vals(K.cov2(T, W, m))
    gi = vals(K.gi)
    dR = 0.5 * (np.einsum('cd,dabc->ab', gi, U) + np.einsum('cd,dbac->ab', gi, U)
                - np.einsum('cd,dcab->ab', gi, U) - np.einsum('cd,abcd->ab', gi, U))
    box = 0.5 * np.einsum('cd,dcab->ab', gi, U)
    return dR, box, U


def lin_riemann_down(K, h, U):
    """delta R_abcd (all indices down) at the point."""
    Rm = K.riemann()
    hv = vals(h)
    dR = 0.5 * (np.einsum('cbad->abcd', U) - np.einsum('cabd->abcd', U)
                - np.einsum('dbac->abcd', U) + np.einsum('dabc->abcd', U))
    dR += 0.5 * (np.einsum('ae,ebcd->abcd', hv, Rm) - np.einsum('be,eacd->abcd', hv, Rm))
    return dR


def contract4(T, u1, u2, u3, u4):
    return np.einsum('abcd,a,b,c,d->', T, u1, u2, u3, u4)
