"""Basis second-order pair fields on the +88 deg contour with a chosen neutral prescription, and their
evaluation on local rings (Taylor continuation), the horizon ring and as formal scri series."""
import numpy as np, warnings
from functools import lru_cache
from numpy.polynomial import polynomial as P
from numpy.polynomial import chebyshev as ch
import parents as PA
import taylor as T
from second import SectorSolve, pair_force, pair_tensor, omega, emm, PAR, cterm_value
from phase_source import projections, Grid
from projections import quadrature, ylm, angular_jet, even_metric, odd_metric, background
from curvature import einstein, metric_jet
import sympy as sp
warnings.filterwarnings("ignore")
U_ = sp.symbols("u", real=True)


def sectors_for(pa, pb):
    """(L, parity) sectors with nonzero source by parity selection, l1=l2=2; L>=|M|."""
    M = emm(pa, pb)
    nodd = (pa[0] == "O") + (pb[0] == "O")
    out = []
    for L in range(abs(M), 5):
        par = "even" if (L + nodd) % 2 == 0 else "odd"
        if L == 0 and par == "odd":
            continue
        out.append((L, par))
    return out


@lru_cache(None)
def dipole_matrix_fn():
    """Return f(r, w) -> 3x3 A with projections(G1[h]) for (Qtr,Qrr,Qr) = A @ (h_tr,h_rr,j_r), gauge h_tt=K=j_t=0."""
    u, wts = quadrature(6)
    y = ylm(1, 0)
    jy = angular_jet(y)(u); jdu = angular_jet(sp.diff(y, U_))(u)
    def A(r, w):
        r = np.atleast_1d(r); n = len(r)
        cols = []
        for which in range(3):
            z = np.zeros((3, n), complex); one = np.ones(n, complex)
            jets = [z.copy(), z.copy(), z.copy()]
            jets[which] = np.array([one, 0*one, 0*one])
            ex = [np.repeat(j, len(u), axis=1) for j in jets]
            uu = np.tile(u, n)
            h = metric_jet(uu, [(0, 1, ex[0], angular_jet(y)(uu)), (1, 1, ex[1], angular_jet(y)(uu)),
                                (1, 2, ex[2], angular_jet(sp.diff(y, U_))(uu))], w, 0)
            bg = background(np.repeat(r, len(u)), uu)
            G = einstein({(0,): bg, (1,): h}, ((0,), (1,)))[(1,)]
            q = projections(r, u, wts, G, 1, 0)
            cols.append(np.array([q["Qtr"], q["Qrr"], q["Qr"]]))
        return np.stack(cols, axis=1)  # (3 eq, 3 unknown, n)
    return A


def dipole_fields(r, q, w):
    A = dipole_matrix_fn()(r, w)
    rhs = np.array([q["Qtr"], q["Qrr"], q["Qr"]])
    sol = np.linalg.solve(np.moveaxis(A, 2, 0), np.moveaxis(rhs, 1, 0)[..., None])[..., 0]
    return sol[:, 0], sol[:, 1], sol[:, 2]   # h_tr, h_rr, j_r


def sector_metric(grid, L, M, par, w, q, psi, dpsi, u):
    """Phase-factored metric jet tuple of one second-order sector on grid points x angles."""
    r = grid.r; s = -1j*w; f = 1-2/r
    def jets(vals):
        out = []
        for v in vals:
            d1 = grid.dr(w, v)
            out.append([v, d1, grid.dr(w, d1)])
        return np.asarray(out)
    nr = len(r); uu = np.tile(u, nr)
    if L == 0:
        hrr = -r*q["Qtr"]/(f*s); htr = r/(2*s*f)*(q["Qrr"]+f*f*hrr/r**2); z = 0*r
        J = jets([z, htr, hrr, z])
        return even_metric(uu, 0, M, w, np.repeat(J, len(u), axis=2))
    if L == 1 and par == "odd":
        J = jets([0*r, q["Pr"]/s**2])
        return odd_metric(uu, 1, M, w, np.repeat(J, len(u), axis=2))
    if L == 1:
        htr, hrr, jr = dipole_fields(r, q, w)
        J = np.repeat(jets([htr, hrr, jr]), len(u), axis=2)
        y = ylm(1, M)
        return metric_jet(uu, [(0, 1, J[0], angular_jet(y)(uu)), (1, 1, J[1], angular_jet(y)(uu)),
                               (1, 2, J[2], angular_jet(sp.diff(y, U_))(uu)),
                               (1, 3, J[2], angular_jet(sp.I*M*y)(uu))], w, M)
    lam = L*(L+1); mu = lam-2
    if par == "odd":
        curl = mu*psi/(2*r); dcurl = mu*(dpsi-psi/r)/(2*r)
        ht = f*r*r/mu*(dcurl+2*curl/r-q["Pt"]); hr = r*r/(f*mu)*(q["Pr"]+s*curl)
        J = jets([ht, hr])
        return odd_metric(uu, L, M, w, np.repeat(J, len(u), axis=2))
    cap = mu+6/r; n = mu/2
    coef = (n*(n+1)*r*r+3*n*r+6)/(r*r*(n*r+3))
    k = f*dpsi+coef*psi-4*r*r*f*f*q["Qtt"]/(lam*cap)
    hrr = r*grid.dr(w, k)/f+cap*(lam*psi/(2*r)-k)/(2*f*f)
    htr = s*(r*k-cap*psi/2)/f-2*r*r*q["Qtr"]/lam
    htt = f*(q["Qsharp"]+f*hrr)
    J = jets([htt, htr, hrr, r*r*k])
    return even_metric(uu, L, M, w, np.repeat(J, len(u), axis=2))


class PairField:
    """One basis pair (pa,pb). Field representation: contour solve at `angle` (the cubic contour), corrected by
    alpha*phi_in so that its horizon value equals the prescribed one from +-aux solves (valid selection for
    neutral pairs); prescription 'mean'|'minus'|'plus' on axis, physical side off axis."""
    def __init__(self, pa, pb, angle=60., degree=16, angular=10, points=24, presc="mean", aux=88.):
        self.pa, self.pb = pa, pb
        self.W, self.M = omega(pa, pb), emm(pa, pb)
        self.all = sectors_for(pa, pb)
        self.rad = [s for s in self.all if s[0] >= 2]
        self.angular = angular; self.presc = presc
        kw = dict(degree=degree, angular=angular, points=points, verbose=False)
        self.A = SectorSolve(pa, pb, self.rad, angle=angle, **kw)
        self.grid = self.A.grids[self.rad[0]]
        self.sigma = self.A.sigma; self.y = 1-self.sigma
        crit = -np.degrees(np.angle(self.W))
        self.onaxis = abs(self.W.real) < 1e-12
        self.neutral = crit > angle-5
        self.P_ = self.M_ = None
        if self.neutral:
            self.P_ = SectorSolve(pa, pb, self.rad, angle=aux, **kw)
            self.M_ = SectorSolve(pa, pb, self.rad, angle=-aux, **kw)
            self.phi = {sec: T.phi_in(sec[0], sec[1], self.W, 6000) for sec in self.rad}
        self.set_presc(presc)

    def set_presc(self, presc):
        self.presc = presc
        self.alpha = {s: 0j for s in self.rad}; self.scri = {}
        if self.neutral:
            if self.onaxis:
                wp, wm = {"minus": (1., 0.), "plus": (0., 1.), "mean": (.5, .5)}[presc]
            else:
                wp, wm = (1., 0.) if self.W.real > 0 else (0., 1.)
            for sec in self.rad:
                hor = wp*self.P_.solution[sec]["ureg"][-1]+wm*self.M_.solution[sec]["ureg"][-1]
                self.alpha[sec] = (hor-self.A.solution[sec]["ureg"][-1])/self.phi[sec][0]
                self.scri[sec] = wp*self.P_.solution[sec]["ureg"][0]+wm*self.M_.solution[sec]["ureg"][0]
        else:
            for sec in self.rad:
                self.scri[sec] = self.A.solution[sec]["ureg"][0]
        self.c = self.alpha
        self.node = {}
        for sec in self.rad:
            d = self.A.solution[sec]
            ureg = d["ureg"]
            raw = ureg-cterm_value(self.sigma, d["coeff"])
            draw = self._ddy(ureg)+cterm_value(self.sigma, d["coeff"], 1)
            if self.alpha[sec] != 0:
                ph = self.phi[sec]
                raw = raw+self.alpha[sec]*T.evaluate(ph, self.y)
                draw = draw+self.alpha[sec]*T.evaluate(ph, self.y, 1)
            self.node[sec] = (raw, draw)

    def _ddy(self, vals):
        g = self.grid; out = np.zeros_like(vals)
        deg = g.order
        X = -np.cos(np.pi*np.arange(deg+1)/deg)
        D = np.linalg.solve(ch.chebvander(X, deg).T, (ch.chebvander(X, deg-1) @ ch.chebder(np.eye(deg+1), axis=0)).T).T
        for p, idx in enumerate(g.maps):
            lo, hi = g.bounds[p], g.bounds[p+1]
            dt = D @ vals[idx]*2/(hi-lo)
            t = g.t[idx]
            dydt = -g.a/(g.a+(1-g.a)*t)**2
            out[idx] = dt/dydt
        return out

    def scri_const(self, sec):
        """x^0 coefficient of the h-factored raw master at scri (= ureg at sigma=0) in the prescription."""
        return self.scri[sec]

    def horizon_value(self, sec):
        raw, _ = self.node[sec]
        return raw[-1]   # t=1 node is y=0

    def metric_on_ring(self, grid, u, center_index=None, tensor=None):
        """Metric jet tuple (sum over sectors) on a ring grid; center_index: node index of the ring center
        (None means the horizon ring centered at y=0)."""
        if tensor is None:
            tensor = pair_tensor(self.pa, self.pb, grid, u)
        r = grid.r; wts = quadrature(self.angular)[1]
        total = None
        n = len(r)
        for sec in self.all:
            L, par = sec
            q = projections(r, u, wts, -tensor, L, self.M)
            psi = dpsi = None
            if L >= 2:
                dq = {k: grid.dr(self.W, v) for k, v in q.items()}
                from projections import master_source
                force = r*r*master_source(r, L, self.W, q, dq)[PAR[par]]
                a, b, c, den = T.coeffs(L, par, self.W)
                if center_index is None:
                    y0 = 0.; rho = abs(grid.y[0])
                    U0 = self.horizon_value(sec); U1 = None
                else:
                    y0 = self.y[center_index]; rho = abs(grid.y[0]-y0)
                    U0, U1 = self.node[sec][0][center_index], self.node[sec][1][center_index]
                eta = grid.y-y0
                rhs_vals = P.polyval(grid.y, den)*force/2
                cf = np.fft.fft(rhs_vals)/n
                nn = n//2
                rhs = np.array([cf[k]/rho**k for k in range(nn)])
                Uc = T.solve(T.shift(a, y0), T.shift(b, y0), T.shift(c, y0), rhs, U0, U1, nn-2)
                psi = P.polyval(eta, Uc)
                dpsi = grid.yp*P.polyval(eta, P.polyder(Uc))+1j*self.W*grid.hp*psi
            m = sector_metric(grid, L, self.M, par, self.W, q, psi, dpsi, u)
            total = m if total is None else tuple(x+yv for x, yv in zip(total, m))
        return total
