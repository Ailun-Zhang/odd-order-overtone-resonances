"""Second-order RWZ sectors sourced by arbitrary single-parity l=2 parents, solved on a complex contour.

A parent is (kind, label), kind in 'E','O', label in '0','1','c0','c1'. A pair (pa,pb) with pa==pb gives the
a^2 coefficient (ordinary powers); pa!=pb gives the full ab cross coefficient. Output sector (L, M, parity).
Compact force = r^2 * master_source (same normalization as the cubic solver); U_reg = U_raw + cterm(r).
"""
import sys, time
from functools import lru_cache
import numpy as np
from numpy.polynomial import polynomial as P
import parents as PA
from phase_source import Grid, projections, background, ring
from projections import quadrature, master_source, sphere
from curvature import einstein
from multidomain import MultiDomain
from sample import BOUNDS
from bondi import LaurentSphere
from scri_parents import first_any

PAR = {"even": 0, "odd": 1}


def omega(pa, pb):
    return PA.FREQ[pa[1]] + PA.FREQ[pb[1]]


def emm(pa, pb):
    return PA.emm(pa[1]) + PA.emm(pb[1])


def pair_tensor(pa, pb, grid, u):
    bg = background(np.repeat(grid.r, len(u)), np.tile(u, len(grid.r)))
    if pa == pb:
        g = {(0,): bg, (1,): PA.metric(*pa, grid, u)}
        return einstein(g, ((0,), (1,), (2,)))[(2,)]
    g = {(0, 0): bg, (1, 0): PA.metric(*pa, grid, u), (0, 1): PA.metric(*pb, grid, u)}
    return einstein(g, ((0, 0), (1, 0), (0, 1), (1, 1)))[(1, 1)]


def pair_force(pa, pb, grid, angular, sectors):
    """Compact forces r^2 S for sectors [(L, parity)] at grid points (grid must support dr)."""
    u, wts = quadrature(angular)
    G = pair_tensor(pa, pb, grid, u)
    W, M = omega(pa, pb), emm(pa, pb)
    out = []
    for L, par in sectors:
        q = projections(grid.r, u, wts, -G, L, M)
        dq = {k: grid.dr(W, v) for k, v in q.items()}
        out.append(grid.r**2*master_source(grid.r, L, W, q, dq)[PAR[par]])
    return np.asarray(out)


def ring_means(fn, centers, n=24, step=.27):
    """Mean of fn(grid) over local circles (value at the center); fn returns (k, points)."""
    phase = np.exp(2j*np.pi*np.arange(n)/n)
    modes = np.fft.fftfreq(n, d=1/n)
    res = []
    for y0 in np.atleast_1d(centers):
        rad = step*min(abs(y0), abs(1-y0), 1-abs(y0))
        t = rad*phase
        g = Grid(y0+t, lambda v, t=t: np.fft.ifft(np.fft.fft(v)*modes)/t)
        res.append(fn(g).mean(axis=1))
    return np.asarray(res).T


def pencil(sig, L, par, w, g, gp, gpp):
    p = sig**2*(1-sig)
    if par == "even":
        lam = (L-1)*(L+2)/2
        pot = (2*(lam+1)+3*sig+4.5*sig**2/lam+2.25*sig**3/lam**2)/(1+1.5*sig/lam)**2
    else:
        pot = L*(L+1)-3*sig
    return p*gpp+(2*sig-3*sig**2-4j*w*(1-2*sig**2))*gp+(8j*w*sig+16*w*w*(1+sig)-pot)*g


def cterm_force(sig, L, par, w, coeff):
    """Pencil applied to sum_j coeff[j] r^j, r=2/sig (j>=1)."""
    out = 0
    for j, b in coeff.items():
        v = b*(2/sig)**j
        out = out+pencil(sig, L, par, w, v, -j*v/sig, j*(j+1)*v/sig**2)
    return out


def cterm_value(sig, coeff, deriv=0):
    out = 0
    for j, b in coeff.items():
        v = b*(2/sig)**j
        out = out + (v if deriv == 0 else -j*v/sig)   # d/dsigma
    return out


def wave_x(space, L, par, rate, v):
    x, f = space.x, space.f
    lam = L*(L+1); n = (lam-2)/2
    pot = f*(lam*x*x-6*x**3) if par == "odd" else 2*f*x*x*(n*n*(n+1)+3*n*n*x+9*n*x*x+9*x**3)/(n+3*x)**2
    star = f*space.dr(v)
    return f*space.dr(star)-2*rate*star-pot*v


def scri_data(pa, pb, sectors, rho=.023, ns=44, nu=14, jmin=-4):
    """Laurent data at scri: {sector: (cterm coeff {j: b_j of r^j}, left Taylor coeffs in sigma, pole check)}."""
    s = LaurentSphere(rho, ns, nu)
    W, M = omega(pa, pb), emm(pa, pb); rate = -1j*W
    fa = first_any(s, *pa); fb = first_any(s, *pb)
    ra, rb = -1j*PA.FREQ[pa[1]], -1j*PA.FREQ[pb[1]]
    ma, mb = PA.emm(pa[1]), PA.emm(pb[1])
    def jets(h, rt, m):
        d = s.deriv(h, rt, m); dd = s.deriv(d, rt, m)
        return tuple(v.reshape((-1,)+v.shape[2:]) for v in (h, d, dd))
    g0 = jets(s.g0(), 0, 0)
    if pa == pb:
        G = einstein({(0,): g0, (1,): jets(fa[1], ra, ma)}, ((0,), (1,), (2,)))[(2,)]
    else:
        G = einstein({(0, 0): g0, (1, 0): jets(fa[1], ra, ma), (0, 1): jets(fb[1], rb, mb)},
                     ((0, 0), (1, 0), (0, 1), (1, 1)))[(1, 1)]
    from projections import project
    sh = -G.reshape((s.n, len(s.u), 4, 4))
    f = s.f[:, None]
    st = sh.copy()
    st[:, :, 1, 1] = sh[:, :, 1, 1]-2*sh[:, :, 0, 1]/f+sh[:, :, 0, 0]/f**2
    st[:, :, 0, 1] = st[:, :, 1, 0] = sh[:, :, 0, 1]-sh[:, :, 0, 0]/f
    st[:, :, 1, 2:] = st[:, :, 2:, 1] = sh[:, :, 1, 2:]-sh[:, :, 0, 2:]/f[:, :, None]
    phase = s.f**(-4*rate)
    out = {}
    for L, par in sectors:
        vals = [project(r, s.u, s.w, row, L, M) for r, row in zip(s.r, st)]
        q = {k: np.array([v[k] for v in vals]) for k in vals[0]}
        dq = {k: s.dr(v)-rate*v/s.f for k, v in q.items()}
        rhs = s.f*master_source(s.r, L, W, q, dq)[PAR[par]]
        # formal raw series in r*-factoring, poles only (constant term left free = 0)
        series = np.zeros_like(s.x)
        for j in range(jmin, 0):
            c = s.coeff(rhs-wave_x(s, L, par, rate, series), j+1)/(2*rate*j)
            series = series + c*s.x**j
        resid_poles = [abs(s.coeff(rhs-wave_x(s, L, par, rate, series), j)) for j in range(jmin, 0)]
        jf = series*phase
        coeff = {-j: -s.coeff(jf, j) for j in range(jmin, 0)}          # cterm = -(pole part) in h-factoring
        cfun = sum(b*s.r**j for j, b in coeff.items())
        lc = wave_x(s, L, par, rate, cfun/phase)
        reg = (rhs+lc)*phase/(s.x*s.x*s.f)
        left = np.array([s.coeff(reg, j)/2**j for j in range(12)])
        poles = max(abs(s.coeff(reg, j)) for j in range(-5, 0))
        out[L, par] = (coeff, left, dict(rhs_lowest=[abs(s.coeff(rhs, j)) for j in range(-4, 1)],
                                          resid=max(resid_poles), reg_pole=poles))
    return out


def horizon_data(pa, pb, sectors, angular, radius=.21, n=72):
    g = ring(0., radius, n)
    raw = pair_force(pa, pb, g, angular, sectors)
    co = np.fft.fft(raw, axis=1)/n
    res = {}
    for i, sec in enumerate(sectors):
        neg = [abs(co[i, -k])*radius**k for k in (1, 2, 3)]
        res[sec] = (co[i, :24]/radius**np.arange(24), neg)
    return res


class SectorSolve:
    """Contour solution of one or more output sectors of one parent pair."""
    def __init__(self, pa, pb, sectors, angle=60., degree=16, angular=10, points=24, verbose=True):
        self.pa, self.pb, self.sectors = pa, pb, list(sectors)
        self.W = omega(pa, pb); self.M = emm(pa, pb)
        t0 = time.time()
        self.scri = scri_data(pa, pb, self.sectors)
        self.hor = horizon_data(pa, pb, self.sectors, angular)
        self.grids = {sec: MultiDomain(ell=sec[0], parity=sec[1], angle=angle, degree=degree, boundaries=BOUNDS)
                      for sec in self.sectors}
        g = next(iter(self.grids.values()))
        self.sigma = g.sigma; self.t = g.t
        s = g.sigma; y = 1-s
        self.near = abs(s) < .021; self.hz = abs(y) < .13
        bulk = ~(self.near | self.hz)
        raw = np.zeros((len(self.sectors), len(s)), complex)
        idx = np.flatnonzero(bulk)
        uniq, inv = np.unique(np.round(y[idx], 14), return_inverse=True)
        vals = ring_means(lambda gr: pair_force(pa, pb, gr, angular, self.sectors), uniq, n=points)
        raw[:, idx] = vals[:, inv]
        self.solution = {}
        for i, sec in enumerate(self.sectors):
            L, par = sec
            coeff, left, chk = self.scri[sec]
            right, neg = self.hor[sec]
            force = np.empty_like(s)
            force[self.near] = P.polyval(s[self.near], left)
            force[self.hz] = P.polyval(y[self.hz], right)+cterm_force(s[self.hz], L, par, self.W, coeff)
            force[bulk] = raw[i, bulk]+cterm_force(s[bulk], L, par, self.W, coeff)
            G = self.grids[sec]
            ureg = G.solve(self.W, force)
            self.solution[sec] = dict(ureg=ureg, coeff=coeff, force=force, checks=chk, hneg=neg)
        if verbose:
            print("pair", pa, pb, "sectors", self.sectors, "seconds", round(time.time()-t0, 1), flush=True)

    def raw_at_nodes(self, sec):
        d = self.solution[sec]
        return d["ureg"]-cterm_value(self.sigma, d["coeff"])
