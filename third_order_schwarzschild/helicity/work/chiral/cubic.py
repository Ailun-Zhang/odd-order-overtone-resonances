"""Generalized cubic channel solve: arbitrary helicity/parity combinations in each parent slot,
mixed-parity second-order fields (fields.PairField), polar and axial (2,2) outputs, Bondi endpoints."""
import time, warnings
import numpy as np
from numpy.polynomial import polynomial as P
import parents as PA
from fields import PairField, sectors_for, dipole_fields
from second import pencil, wave_x, pair_tensor, PAR
from phase_source import Grid, projections, background, ring
from projections import quadrature, master_source, sphere, project
from curvature import einstein
from multidomain import MultiDomain
from sample import BOUNDS
from bondi import LaurentSphere
from scri_parents import first_any
warnings.filterwarnings("ignore")
BASIS = {"E0": ("E", "0"), "O0": ("O", "0"), "E1": ("E", "1"), "O1": ("O", "1"),
         "Ec0": ("E", "c0"), "Oc0": ("O", "c0"), "Ec1": ("E", "c1"), "Oc1": ("O", "c1")}


def helicity(h, label):
    """Combo {basis name: coef} of a helicity or parity parent at a slot label."""
    side = "-" if label.startswith("c") else "+"
    if h in ("E", "O"):
        return {h+label: 1.}
    return {k+label: v for k, v in PA.HEL[(h, side)].items() if v != 0}


class Chan:
    """Trilinear channel. slots: list of (combo, label); identical positive slots use the a^2 b form."""
    def __init__(self, slots, same_positive, w2=None):
        self.slots = slots
        self.w2 = {} if w2 is None else dict(w2)
        if same_positive:     # (P,P,N): keys (2,1)
            (cP, lP), _, (cN, lN) = slots
            self.K1 = {(1, 0): (cP, lP), (0, 1): (cN, lN)}
            self.K2 = {(2, 0): ("aa", cP, cP), (1, 1): ("ab", cP, cN)}
            self.KC = (2, 1)
        else:
            (c1, l1), (c2, l2), (c3, l3) = slots
            self.K1 = {(1, 0, 0): (c1, l1), (0, 1, 0): (c2, l2), (0, 0, 1): (c3, l3)}
            self.K2 = {(1, 1, 0): ("ab", c1, c2), (1, 0, 1): ("ab", c1, c3), (0, 1, 1): ("ab", c2, c3)}
            self.KC = (1, 1, 1)
        n = len(self.KC)
        self.zero = (0,)*n
        self.orders = (self.zero, *self.K1, *self.K2, self.KC)
        self.lab = {k: v[1] for k, v in self.K1.items()}

    def freq(self, key):
        return sum(n*PA.FREQ[self.lab[k1]] for k1 in self.K1 for n in [sum(a*b for a, b in zip(key, k1))])

    def m(self, key):
        return sum(sum(a*b for a, b in zip(key, k1))*PA.emm(self.lab[k1]) for k1 in self.K1)

    def rate(self, key):
        return -1j*self.freq(key)

    def pair_terms(self, key):
        """List of (coef, (basis_a, basis_b)) for the second-order field at key; basis pair (x,x) = a^2 field."""
        kind, ca, cb = self.K2[key]
        out = {}
        if kind == "aa":
            items = list(ca.items())
            for i, (p, cp) in enumerate(items):
                out[(p, p)] = out.get((p, p), 0)+cp*cp
                for q, cq in items[i+1:]:
                    k = tuple(sorted((p, q)))
                    out[k] = out.get(k, 0)+cp*cq
        else:
            for p, cp in ca.items():
                for q, cq in cb.items():
                    if p == q:
                        out[(p, p)] = out.get((p, p), 0)+2*cp*cq
                    else:
                        k = tuple(sorted((p, q)))
                        out[k] = out.get(k, 0)+cp*cq
        return [(c, k) for k, c in out.items() if c != 0]


class Fields:
    """Cache of basis PairFields keyed by sorted basis-name pairs."""
    def __init__(self, presc="mean", angle=60., degree=16, angular=10, points=24):
        self.presc, self.kw = presc, dict(angle=angle, degree=degree, angular=angular, points=points)
        self.cache = {}

    def set_presc(self, presc):
        self.presc = presc
        for pf in self.cache.values():
            pf.set_presc(presc)

    def get(self, key):
        if key not in self.cache:
            a, b = key
            t0 = time.time()
            self.cache[key] = PairField(BASIS[a], BASIS[b], presc=self.presc, **self.kw)
            print("  pair field", key, "sectors", self.cache[key].all, "c", {s: complex(np.round(v, 12)) for s, v in self.cache[key].c.items()},
                  round(time.time()-t0, 1), "s", flush=True)
        return self.cache[key]


def combine(parts):
    out = None
    for c, m in parts:
        t = tuple(c*x for x in m)
        out = t if out is None else tuple(a+b for a, b in zip(out, t))
    return out


def channel_forces(chans, F, grid, angular, center_index):
    """Raw compact cubic forces (polar, axial) for each channel at ring points."""
    u, wts = quadrature(angular)
    r = grid.r
    bg = background(np.repeat(r, len(u)), np.tile(u, len(r)))
    pm = {}
    def parent(name):
        if name not in pm:
            pm[name] = PA.metric(*BASIS[name], grid, u)
        return pm[name]
    fm = {}
    def pairm(key):
        if key not in fm:
            fm[key] = F.get(key).metric_on_ring(grid, u, center_index)
        return fm[key]
    out = []
    for ch in chans:
        g = {ch.zero: bg}
        for k, (combo, lab) in ch.K1.items():
            g[k] = combine([(c, parent(n)) for n, c in combo.items()])
        for k in ch.K2:
            wk = ch.w2.get(k, 1.)
            if wk != 0:
                g[k] = combine([(wk*c, pairm(pk)) for c, pk in ch.pair_terms(k)])
        G = einstein(g, ch.orders)[ch.KC]
        w = ch.freq(ch.KC)
        q = projections(r, u, wts, -G, 2, ch.m(ch.KC))
        dq = {k: grid.dr(w, v) for k, v in q.items()}
        se, so = master_source(r, 2, w, q, dq)
        out.append(np.array([r*r*se, r*r*so]))
    return np.array(out)   # (nchan, 2, points)


def bulk_values(chans, F, mgrid, angular, points=24, step=.27):
    s = mgrid.sigma; y = 1-s
    mask = (abs(s) >= .016) & (abs(1-s) >= .11)
    idx = np.flatnonzero(mask)
    vals = np.zeros((len(chans), 2, len(s)), complex)
    phase = np.exp(2j*np.pi*np.arange(points)/points)
    modes = np.fft.fftfreq(points, d=1/points)
    done = {}
    t0 = time.time()
    for n_i, i in enumerate(idx):
        key = round(float(mgrid.t[i]), 14)
        if key in done:
            vals[:, :, i] = vals[:, :, done[key]]; continue
        y0 = y[i]
        rad = step*min(abs(y0), abs(1-y0), 1-abs(y0))
        t = rad*phase
        g = Grid(y0+t, lambda v, t=t: np.fft.ifft(np.fft.fft(v)*modes)/t)
        vals[:, :, i] = channel_forces(chans, F, g, angular, i).mean(axis=2)
        done[key] = i
        if n_i % 20 == 0:
            print("   bulk node", n_i, "of", len(idx), round(time.time()-t0, 1), "s", flush=True)
    return vals, mask


def counter_parts(s, w, par):
    """Pencil of g1=-sigma/y and g2=-sigma/y^2 (derivatives in sigma)."""
    y = 1-s
    g1 = (-s/y, -1/y**2, -2/y**3)
    g2 = (-s/y**2, -(1+s)/y**3, -(4+2*s)/y**4)
    return [pencil(s, 2, par, w, *g) for g in (g1, g2)]


def horizon_term(s, k, w, par):
    k1, k2 = (k, 0j) if np.ndim(k) == 0 else k
    p1, p2 = counter_parts(s, w, par)
    return k1*p1+k2*p2


def horizon_values(chans, F, angular, radius=.21, n=72):
    g = ring(0., radius, n)
    raw = channel_forces(chans, F, g, angular, None)
    co = np.fft.fft(raw, axis=2)/n
    res = []
    for ci, ch in enumerate(chans):
        w = ch.freq(ch.KC)
        out = []
        for p, par in enumerate(("even", "odd")):
            parts = counter_parts(1-g.y, w, par)
            pc = [np.fft.fft(v)/n for v in parts]
            lau = lambda arr, j: arr[-j]*radius**j
            A = np.array([[lau(pc[0], 3), lau(pc[1], 3)], [lau(pc[0], 2), lau(pc[1], 2)]])
            rhs = -np.array([lau(co[ci, p], 3), lau(co[ci, p], 2)])
            k = tuple(np.linalg.solve(A, rhs))
            hs = raw[ci, p]+horizon_term(1-g.y, k, w, par)
            hco = np.fft.fft(hs)/n
            right = hco[:22]/radius**np.arange(22)
            out.append(dict(k=k, right=right, hpole=max(abs(hco[-j])*radius**j for j in (1, 2, 3))))
        res.append(out)
    return res


def scri_term(s, coeff, w, par):
    return sum(pencil(s, 2, par, w, b*(2/s)**j, -j*b*(2/s)**j/s, j*(j+1)*b*(2/s)**j/s**2) for j, b in enumerate(coeff))


# ---------------- scri (Bondi) endpoint ----------------
def odd_master(space, z, rate, l, m):
    """CPM master (factored) of an outgoing-coordinate field z, gauge invariant form."""
    hs = sphere(l, m)(space.u)
    w = 2*np.pi*space.w
    lam = l*(l+1); mu = lam-2
    def proj(a):
        return np.einsum("nx,x->n", a, w)
    X = np.stack(np.broadcast_arrays(hs[3], hs[4]), axis=1)
    Xup = np.einsum("xab,xb->xa", space.inv_omega, X)
    ha = [proj(np.einsum("nxa,xa->nx", z[:, :, a, 2:], Xup.conj()))/lam for a in (0, 1)]
    t = np.empty((len(w), 2, 2), complex)
    t[:, 0, 0], t[:, 0, 1], t[:, 1, 0], t[:, 1, 1] = hs[8], hs[9], hs[9], hs[10]
    Xt = space.inv_omega@t@space.inv_omega
    h2 = 2*proj(np.einsum("nxab,xab->nx", z[:, :, 2:, 2:], Xt.conj()))/(lam*mu)
    f = space.f; r = space.r
    hu, hr_out = ha
    ht = hu; hr = hr_out-hu/f                      # Schwarzschild components
    dt = lambda v: rate*v
    drS = lambda v: space.dr(v)-rate*v/f           # d/dr at fixed t
    htt = ht-dt(h2)/2
    hrt = hr-drS(h2)/2+h2/r
    return 2*r/mu*(drS(htt)-dt(hrt)-2*htt/r)


def sphere_pair_q(space, pa, pb, sectors):
    W = PA.FREQ[pa[1]]+PA.FREQ[pb[1]]; M = PA.emm(pa[1])+PA.emm(pb[1]); rate = -1j*W
    fa = first_any(space, *pa); fb = first_any(space, *pb)
    def jets(h, rt, m):
        d = space.deriv(h, rt, m); dd = space.deriv(d, rt, m)
        return tuple(v.reshape((-1,)+v.shape[2:]) for v in (h, d, dd))
    g0 = jets(space.g0(), 0, 0)
    ra, rb = -1j*PA.FREQ[pa[1]], -1j*PA.FREQ[pb[1]]
    if pa == pb:
        G = einstein({(0,): g0, (1,): jets(fa[1], ra, PA.emm(pa[1]))}, ((0,), (1,), (2,)))[(2,)]
    else:
        G = einstein({(0, 0): g0, (1, 0): jets(fa[1], ra, PA.emm(pa[1])), (0, 1): jets(fb[1], rb, PA.emm(pb[1]))},
                     ((0, 0), (1, 0), (0, 1), (1, 1)))[(1, 1)]
    sh = -G.reshape((space.n, len(space.u), 4, 4)); f = space.f[:, None]
    st = sh.copy()
    st[:, :, 1, 1] = sh[:, :, 1, 1]-2*sh[:, :, 0, 1]/f+sh[:, :, 0, 0]/f**2
    st[:, :, 0, 1] = st[:, :, 1, 0] = sh[:, :, 0, 1]-sh[:, :, 0, 0]/f
    st[:, :, 1, 2:] = st[:, :, 2:, 1] = sh[:, :, 1, 2:]-sh[:, :, 0, 2:]/f[:, :, None]
    out = {}
    for L, par in sectors:
        vals = [project(r, space.u, space.w, row, L, M) for r, row in zip(space.r, st)]
        out[L, par] = {k: np.array([v[k] for v in vals]) for k in vals[0]}
    return out, W, M


def sphere_pair_field(space, pf):
    """Raw second-order RW/low gauge metric of a basis PairField in outgoing coordinates on the sphere."""
    qq, W, M = sphere_pair_q(space, pf.pa, pf.pb, pf.all)
    rate = -1j*W; r = space.r; f = space.f; x = space.x
    phase = f**(-4*rate)
    h2 = np.zeros_like(space.g0())
    wder = lambda v: space.dr(v)-rate*v/f
    for L, par in pf.all:
        q = qq[L, par]
        y, yu, yp, xu, xp = sphere(L, M)(space.u)[:5]
        y = np.broadcast_to(y, space.u.shape)
        if L >= 2:
            from projections import master_source as ms
            dq = {k: space.dr(v)-rate*v/space.f for k, v in q.items()}
            rhs = f*ms(r, L, W, q, dq)[PAR[par]]
            def series_with(const):
                ser = np.zeros_like(x)
                for j in range(-4, space.second_degree+1):
                    if j == 0:
                        ser = ser+const
                    else:
                        c = space.coeff(rhs-wave_x(space, L, par, rate, ser), j+1)/(2*rate*j)
                        ser = ser+c*x**j
                return ser
            s0 = series_with(0.)
            alpha = space.coeff(s0*phase, 0)
            psi = series_with(pf.scri_const((L, par))-alpha)
            lam = L*(L+1); mu = lam-2; n = mu/2; cap = mu+6/r
        if par == "even" and L != 1:
            if L == 0:
                htt = np.zeros_like(r); r2k = htt.copy()
                hrr = -r*q['Qtr']/(f*rate); htr = r*(q['Qrr']+f*f*hrr/r**2)/(2*rate*f)
            else:
                A = (n*(n+1)*r*r+3*n*r+6)/(r*r*(n*r+3))
                K = f*wder(psi)+A*psi-4*r*r*f*f*q['Qtt']/(lam*cap)
                hrr = r*wder(K)/f+cap*(lam*psi/(2*r)-K)/(2*f*f)
                htr = rate*(r*K-cap*psi/2)/f-2*r*r*q['Qtr']/lam
                htt = f*(q['Qsharp']+f*hrr); r2k = r*r*K
            h2[:, :, 0, 0] += htt[:, None]*y
            h2[:, :, 0, 1] += (htr+htt/f)[:, None]*y; h2[:, :, 1, 0] += (htr+htt/f)[:, None]*y
            h2[:, :, 1, 1] += (hrr+2*htr/f+htt/f**2)[:, None]*y
            h2[:, :, 2:, 2:] += r2k[:, None, None, None]*y[:, None, None]*space.omega
        elif par == "even":   # polar dipole, gauge h_tt=K=j_t=0
            htr, hrr, jr = dipole_fields(r, q, W)
            h2[:, :, 0, 1] += htr[:, None]*y; h2[:, :, 1, 0] += htr[:, None]*y
            h2[:, :, 1, 1] += (hrr+2*htr/f)[:, None]*y
            for a, vec in ((2, yu), (3, yp)):
                h2[:, :, 1, a] += jr[:, None]*vec; h2[:, :, a, 1] += jr[:, None]*vec
        else:
            if L == 1:
                ht = np.zeros_like(r); hr = q['Pr']/rate**2
            else:
                curl = mu*psi/(2*r)
                ht = f*r*r/mu*(wder(curl)+2*curl/r-q['Pt']); hr = r*r/(f*mu)*(q['Pr']+rate*curl)
            for a, vec in ((2, xu), (3, xp)):
                h2[:, :, 0, a] += ht[:, None]*vec; h2[:, :, a, 0] += ht[:, None]*vec
                h2[:, :, 1, a] += (hr+ht/f)[:, None]*vec; h2[:, :, a, 1] += (hr+ht/f)[:, None]*vec
    return h2


def scri_endpoint(ch, F, rho=.023, ns=56, nu=20):
    s = LaurentSphere(rho, ns, nu, 20, 14)
    KC = ch.KC
    fb = {}
    def first(name):
        if name not in fb:
            fb[name] = first_any(s, *BASIS[name])
        return fb[name]
    h1, xi1, b1 = {}, {}, {}
    for k, (combo, lab) in ch.K1.items():
        h1[k] = sum(c*first(n)[1] for n, c in combo.items())
        xi1[k] = sum(c*first(n)[2] for n, c in combo.items())
        b1[k] = sum(c*first(n)[3] for n, c in combo.items())
    sp_cache = {}
    def spf(key):
        if key not in sp_cache:
            sp_cache[key] = sphere_pair_field(s, F.get(key))
        return sp_cache[key]
    h2 = {k: ch.w2.get(k, 1.)*sum(c*spf(pk) for c, pk in ch.pair_terms(k)) for k in ch.K2}
    def lies(xis, fields):
        out = {}
        for ki, xi in xis.items():
            for kj, h in fields.items():
                k = tuple(a+b for a, b in zip(ki, kj))
                if any(a > b for a, b in zip(k, KC)):
                    continue
                out[k] = out.get(k, 0)+s.lie(xi, ch.rate(ki), ch.m(ki), h, ch.rate(kj), ch.m(kj))
        return out
    p2 = lies(xi1, {k: -(h1[k]+b1[k])/2 for k in ch.K1})
    xi2, b2 = {}, {}
    for k in ch.K2:
        tr = 0
        for i in ch.K1:
            j = tuple(a-b for a, b in zip(k, i))
            if j in b1:
                a = b1[i][:, :, 2:, 2:]; bb = b1[j][:, :, 2:, 2:]
                tr = tr+np.einsum("xab,nxbc,xcd,nxda->nx", s.inv_omega, a, s.inv_omega, bb)
        tr = tr/(2*s.r[:, None]**2)
        xi2[k], b2[k] = s.to_bondi(h2[k]+p2[k], ch.rate(k), ch.m(k), tr)
    ll = lies(xi1, {k: (2*h1[k]+b1[k])/6 for k in ch.K1})
    j3 = -lies(xi1, h2)[KC]+lies(xi1, ll)[KC]-lies(xi2, b1)[KC]
    rC = ch.rate(KC); mC = ch.m(KC)
    shift = {"even": s.master(j3, rC, 2, mC), "odd": odd_master(s, j3, rC, 2, mC)}
    c2total = 0; n2total = 0
    for k, field in b1.items():
        j = tuple(a-b for a, b in zip(KC, k))
        c1 = s.coeff(field[:, :, 2:, 2:], -1); c2 = s.coeff(b2[j][:, :, 2:, 2:], -1)
        prod = 2*s.projected_tensor_product(c1[None], c2[None], 2, mC)[0]
        c2total += prod; n2total += ch.rate(k)*ch.rate(j)*prod
    contact = {"even": (n2total/rC-rC*c2total)/24, "odd": 0j}
    # raw cubic source on the sphere
    metric = {ch.zero: s.g0(), **h1, **h2}
    jets = {}
    for k, h in metric.items():
        rt = ch.rate(k) if k != ch.zero else 0; mm = ch.m(k) if k != ch.zero else 0
        d = s.deriv(h, rt, mm); dd = s.deriv(d, rt, mm)
        jets[k] = tuple(v.reshape((-1,)+v.shape[2:]) for v in (h, d, dd))
    G = einstein(jets, ch.orders)[KC]
    sh = -G.reshape((s.n, len(s.u), 4, 4)); f = s.f[:, None]
    st = sh.copy()
    st[:, :, 1, 1] = sh[:, :, 1, 1]-2*sh[:, :, 0, 1]/f+sh[:, :, 0, 0]/f**2
    st[:, :, 0, 1] = st[:, :, 1, 0] = sh[:, :, 0, 1]-sh[:, :, 0, 0]/f
    st[:, :, 1, 2:] = st[:, :, 2:, 1] = sh[:, :, 1, 2:]-sh[:, :, 0, 2:]/f[:, :, None]
    vals = [project(r, s.u, s.w, row, 2, mC) for r, row in zip(s.r, st)]
    q = {k: np.array([v[k] for v in vals]) for k in vals[0]}
    dq = {k: s.dr(v)-rC*v/s.f for k, v in q.items()}
    srcs = master_source(s.r, 2, 1j*rC, q, dq)
    phase = s.f**(-4*rC)
    res = {}
    for p, par in enumerate(("even", "odd")):
        rhs = s.f*srcs[p]
        jf = shift[par]*phase
        coeff = {j: s.coeff(jf, j) for j in range(-3, 1)}
        cfun = sum(v*s.x**j for j, v in coeff.items())
        lc = wave_x(s, 2, par, rC, cfun/phase)
        reg = (rhs+lc)*phase/(s.x*s.x*s.f)
        left = np.array([s.coeff(reg, j)/2**j for j in range(11)])
        res[par] = dict(coeff=np.array([coeff[-j] for j in range(4)]), D=contact[par], left=left,
                        scri_pole=max(abs(s.coeff(reg, j)) for j in range(-5, 0)))
    return res


def solve_channels(chans, F, angle=None, degree=16, angular=10, points=24, tag=""):
    t0 = time.time()
    angle = F.kw["angle"] if angle is None else angle
    assert angle == F.kw["angle"]
    mg = {par: MultiDomain(ell=2, parity=par, angle=angle, degree=degree, boundaries=BOUNDS) for par in ("even", "odd")}
    g = mg["even"]
    ends = [scri_endpoint(ch, F) for ch in chans]
    print(" scri endpoints done", round(time.time()-t0, 1), "s", {i: {p: (e[p]["scri_pole"], e[p]["D"]) for p in e} for i, e in enumerate(ends)}, flush=True)
    hz = horizon_values(chans, F, angular)
    print(" horizon done", round(time.time()-t0, 1), "s", [[h["hpole"] for h in hh] for hh in hz], flush=True)
    raw, mask = bulk_values(chans, F, g, angular, points)
    print(" bulk done", round(time.time()-t0, 1), "s", flush=True)
    s = g.sigma; y = 1-s
    out = []
    for ci, ch in enumerate(chans):
        w = ch.freq(ch.KC)
        z = {}
        for p, par in enumerate(("even", "odd")):
            e = ends[ci][par]; h = hz[ci][p]
            vals = []
            for cut, hcut, nterms in ((.021, .13, 11), (.017, .115, 10), (.025, .15, 9)):
                near = abs(s) < cut; hor = abs(y) < hcut; bulk = ~(near | hor)
                assert np.all(mask[bulk])
                force = np.empty_like(s)
                force[near] = P.polyval(s[near], e["left"][:nterms])+horizon_term(s[near], h["k"], w, par)
                force[hor] = P.polyval(y[hor], h["right"])+scri_term(s[hor], e["coeff"], w, par)
                force[bulk] = raw[ci, p, bulk]+scri_term(s[bulk], e["coeff"], w, par)+horizon_term(s[bulk], h["k"], w, par)
                u0 = mg[par].outgoing(w, mg[par].source_rhs(force))
                vals.append((u0+e["D"])*np.sqrt(6)*(1 if par == "even" else -1j))
            z[par] = (vals[0], max(abs(v-vals[0]) for v in vals))
        out.append(z)
    print(" solve done", round(time.time()-t0, 1), "s", flush=True)
    return out
