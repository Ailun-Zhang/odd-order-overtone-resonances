"""Frobenius matching for the ingoing horizon and single outer branch."""
import mpmath as mp
J=mp.j

def closed_coeffs(s, m):
    """p1 = (1-u)(al + ga u), al = 1-s-i nu, ga = -s-3+2im+i nu;
    p0 = b0 + b1 u with A = -s-i nu/2, B = -s-1+im+i nu/2, lam = m^2+h(h-1)-s(s+1):
    b1 = B^2 + sB + (m-nu/2)^2 - is(m-nu/2);  b0 = 2AB + (s+1)(A+B) + nu(m-nu/2) - ism + 2ism - lam."""
    def al(nu, h): return 1 - s - J*nu
    def ga(nu, h): return -s - 3 + 2*J*m + J*nu
    a = [lambda nu, h: al(nu, h),
         lambda nu, h: ga(nu, h) - al(nu, h),
         lambda nu, h: -ga(nu, h)]
    def b0(nu, h):
        A = -s - J*nu/2; B = -s - 1 + J*m + J*nu/2; lam = m**2 + h*(h - 1) - s*(s + 1)
        return 2*A*B + (s + 1)*(A + B) + nu*(m - nu/2) - J*s*m + 2*J*s*m - lam
    def b1(nu, h):
        B = -s - 1 + J*m + J*nu/2
        return B**2 + s*B + (m - nu/2)**2 - J*s*(m - nu/2)
    b = [b0, b1, lambda nu, h: mp.mpc(0)]
    return a, b

class Throat:
    def __init__(self, s, m, delta, dps=50, N=None):
        mp.mp.dps = dps
        self.s, self.m = s, m
        self.delta = mp.mpf(delta)
        self.h = mp.mpf(1)/2 - J*self.delta
        self.hb = mp.mpf(1)/2 + J*self.delta
        self.beta = -s - self.h - J*m
        self.N = N or int(4*dps) + 60
        self._a, self._b = closed_coeffs(s, m)

    def nu_n(self, n):
        return self.m - J*(self.h + n)

    def coeffs(self, nu):
        h = self.h
        a = [mp.mpc(f(nu, h)) for f in self._a]
        b = [mp.mpc(f(nu, h)) for f in self._b]
        return a, b

    # ---- series at u = 0: f = sum c_k u^{e0+k}
    def series0(self, nu, e0, c0, src=None):
        """src: list of coefficients g_j of u^{e0+j-1}... we use convention: source = sum_j G[j] u^{tau+j},
        series f = sum_k c_k u^{tau+k}, equation at order u^{tau+k-1}: A0(tau+k)c_k + A1(tau+k-1)c_{k-1}
        + A2(tau+k-2)c_{k-2} = G[k-1]."""
        a, b = self.coeffs(nu)
        A0 = lambda e: e*(e - 1 + a[0])
        A1 = lambda e: -2*e*(e - 1) + a[1]*e + b[0]
        A2 = lambda e: e*(e - 1) + a[2]*e + b[1]
        A3 = lambda e: b[2]
        N = self.N
        c = [mp.mpc(0)]*(N + 1)
        c[0] = mp.mpc(c0)
        for k in range(1, N + 1):
            rhs = (src[k - 1] if src is not None and k - 1 < len(src) else 0)
            rhs -= A1(e0 + k - 1)*c[k - 1]
            if k >= 2:
                rhs -= A2(e0 + k - 2)*c[k - 2]
            if k >= 3:
                rhs -= A3(e0 + k - 3)*c[k - 3]
            c[k] = rhs/A0(e0 + k)
        return c

    # ---- series at u = 1 in t = 1-u: f = sum c_k t^{e0+k}
    def tcoeffs(self, nu):
        a, b = self.coeffs(nu)
        # p1(1-t) = d0 + d1 t + d2 t^2 ; p0(1-t) = e0 + e1 t + e2 t^2
        d0 = a[0] + a[1] + a[2]; d1 = -a[1] - 2*a[2]; d2 = a[2]
        e0 = b[0] + b[1] + b[2]; e1 = -b[1] - 2*b[2]; e2 = b[2]
        return d0, d1, d2, e0, e1, e2

    def indicial1(self, nu):
        d0, d1, d2, e0, e1, e2 = self.tcoeffs(nu)
        assert abs(d0) < mp.mpf(10)**(-mp.mp.dps + 10), d0
        # B0(e) = e(e-1) - d1 e + e0
        return d1, e0

    def series1(self, nu, e0, c0, src=None):
        """L in t: (1-t) t^2 f_tt - p1(1-t) f_t + p0(1-t) f.  L t^e = t^e B0 + t^{e+1} B1 + t^{e+2} B2.
        source = sum_j G[j] t^{e0+j}; f = sum c_k t^{e0+k}; order t^{e0+k}: B0(e0+k)c_k + B1(.)c_{k-1} + B2 c_{k-2} = G[k]."""
        d0, d1, d2, f0, f1, f2 = self.tcoeffs(nu)
        B0 = lambda e: e*(e - 1) - d1*e + f0
        B1 = lambda e: -e*(e - 1) - d2*e + f1
        B2 = lambda e: f2
        N = self.N
        c = [mp.mpc(0)]*(N + 1)
        if src is None:
            c[0] = mp.mpc(c0)
        else:
            c[0] = src[0]/B0(e0)
        for k in range(1, N + 1):
            rhs = (src[k] if src is not None and k < len(src) else 0)
            rhs -= B1(e0 + k - 1)*c[k - 1]
            if k >= 2:
                rhs -= B2(e0 + k - 2)*c[k - 2]
            c[k] = rhs/B0(e0 + k)
        return c

    def q_pm(self, nu):
        d1, e0 = self.indicial1(nu)
        # e^2 - (1+d1) e + e0 = 0
        S = 1 + d1
        disc = mp.sqrt(S**2 - 4*e0)
        r1, r2 = (S + disc)/2, (S - disc)/2
        qp = self.h - self.s - 1 + J*self.m
        qm = self.hb - self.s - 1 + J*self.m
        # identify
        r = sorted([r1, r2], key=lambda x: abs(x - qp))
        assert abs(r[0] - qp) < mp.mpf(10)**(-mp.mp.dps + 10), (r, qp)
        assert abs(r[1] - qm) < mp.mpf(10)**(-mp.mp.dps + 10), (r, qm)
        return qp, qm

    @staticmethod
    def evals(c, e0, x):
        """value and derivative of sum c_k x^{e0+k}"""
        val = mp.mpc(0); der = mp.mpc(0)
        xp = mp.mpc(1)
        for k, ck in enumerate(c):
            val += ck*xp
            der += ck*(e0 + k)*xp
            xp *= x
        xe = mp.power(x, e0)
        return val*xe, der*xe/x

    def src_expansions(self, nu, tau, sig, cc):
        """g(u) = u^tau (1-u)^sig (cc[0] + cc[1] u). Expansions at u=0 in u^{tau+j} and at t=0 in t^{sig+j}."""
        N = self.N + 2
        # at u=0: (1-u)^sig = sum binom(sig,j)(-u)^j
        bs = [mp.mpc(1)]
        for j in range(1, N):
            bs.append(bs[-1]*(sig - j + 1)/j*(-1))
        G0 = [cc[0]*bs[j] + (cc[1]*bs[j - 1] if j >= 1 else 0) for j in range(N)]
        # at t=0: u^tau = (1-t)^tau ; cc0 + cc1(1-t)
        bt = [mp.mpc(1)]
        for j in range(1, N):
            bt.append(bt[-1]*(tau - j + 1)/j*(-1))
        G1 = [(cc[0] + cc[1])*bt[j] - (cc[1]*bt[j - 1] if j >= 1 else 0) for j in range(N)]
        return G0, G1

    def solve(self, nu, tau, sig, cc=(1, 0), want_parts=False):
        nu = mp.mpc(nu)
        qp, qm = self.q_pm(nu)
        G0, G1 = self.src_expansions(nu, tau, sig, cc)
        x = mp.mpf(1)/2
        # u=0 side
        cin = self.series0(nu, 0, 1)
        fin, fin_d = self.evals(cin, 0, x)
        cp0 = self.series0(nu, tau, 0, G0)
        fp0, fp0_d = self.evals(cp0, tau, x)
        # u=1 side (t = 1/2, d/du = -d/dt)
        cplus = self.series1(nu, qp, 1)
        fpl, fpl_dt = self.evals(cplus, qp, x)
        cp1 = self.series1(nu, sig, None, G1)
        fp1, fp1_dt = self.evals(cp1, sig, x)
        fpl_d, fp1_d = -fpl_dt, -fp1_dt
        # fp0 + C fin = fp1 + a fpl ; derivatives
        # C fin - a fpl = fp1 - fp0
        M = mp.matrix([[fin, -fpl], [fin_d, -fpl_d]])
        rhs = mp.matrix([fp1 - fp0, fp1_d - fp0_d])
        sol = mp.lu_solve(M, rhs)
        if want_parts:
            return sol[1], sol[0]
        return sol[1]

    def wronskian_f(self, nu):
        """W_f = f_in f_+' - f_in' f_+ at u=1/2 (u-derivatives)."""
        nu = mp.mpc(nu)
        qp, qm = self.q_pm(nu)
        x = mp.mpf(1)/2
        cin = self.series0(nu, 0, 1)
        fin, fin_d = self.evals(cin, 0, x)
        cplus = self.series1(nu, qp, 1)
        fpl, fpl_dt = self.evals(cplus, qp, x)
        return fin*(-fpl_dt) - fin_d*fpl

    def wronskian_R(self, nu):
        """W_R = v^{s+1} (R_in R_+' - R_in' R_+) (y-derivatives), constant in y; evaluated at y=1 (u=1/2):
        R = P f, P common -> W_R = v^{s+1} P^2 u_y W_f, v=2, u_y = 1/4, P(1) = 2^{E}."""
        nu = mp.mpc(nu)
        E = -self.s - 1 + J*self.m + J*nu/2
        return mp.power(2, self.s + 1)*mp.power(2, 2*E)/4*self.wronskian_f(nu)

    def residue(self, fun, nu0, rho=mp.mpf('0.3'), K=96):
        tot = mp.mpc(0)
        for k in range(K):
            th = 2*mp.pi*k/K
            dz = rho*mp.expj(th)
            tot += fun(nu0 + dz)*dz
        return tot/K
