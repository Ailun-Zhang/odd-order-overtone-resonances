'Cubic (and general quadratic / linear) Einstein forms on Kerr from the EXACT Einstein tensor of the full metric\n    g = g0 + sum_S e^S h_S,   e_i^2 = 0 (up to 3 slots i = 1, 2, 3),   coefficients = bivariate jets in (dr, dth).'
from functools import lru_cache
import numpy as np
import jets as J


# ----------------------------------------------------------------------------------------------- tables
@lru_cache(None)
def _mons(n):
    """Monomials (i, j) of dr^i dth^j with i + j <= n, ordered by total degree (order-p list is a prefix)."""
    return tuple((i, d - i) for d in range(n + 1) for i in range(d, -1, -1))


@lru_cache(None)
def _ij(n):
    m = _mons(n)
    return np.array([a for a, b in m]), np.array([b for a, b in m])


def _nc(n):
    return (n + 1) * (n + 2) // 2


@lru_cache(None)
def _ptab(ns, n):
    """Sparse structure constants of (nilpotent e-algebra with ns slots) x (jets of order n)."""
    mons = _mons(n)
    idx = {mm: k for k, mm in enumerate(mons)}
    nc, nS = len(mons), 1 << ns
    trip = [(idx[a], idx[b], idx[(a[0] + b[0], a[1] + b[1])]) for a in mons for b in mons if sum(a) + sum(b) <= n]
    X, Y, Z = [], [], []
    for S1 in range(nS):
        for S2 in range(nS):
            if S1 & S2:
                continue
            for k1, k2, k in trip:
                X.append(S1 * nc + k1)
                Y.append(S2 * nc + k2)
                Z.append((S1 | S2) * nc + k)
    X, Y, Z = np.array(X), np.array(Y), np.array(Z)
    o = np.argsort(Z, kind="stable")
    X, Y, Z = X[o], Y[o], Z[o]
    starts = np.r_[0, np.nonzero(np.diff(Z))[0] + 1]
    assert len(starts) == nS * nc and Z[-1] == nS * nc - 1
    return X, Y, starts, np.array(trip)


@lru_cache(None)
def _dtab(n):
    """Maps from jet order n+1 to order n: d/dr and d/dth (source index, factor)."""
    hi = {mm: k for k, mm in enumerate(_mons(n + 1))}
    lo = _mons(n)
    drs = np.array([hi[(i + 1, j)] for i, j in lo])
    drf = np.array([i + 1.0 for i, j in lo])
    dts = np.array([hi[(i, j + 1)] for i, j in lo])
    dtf = np.array([j + 1.0 for i, j in lo])
    return drs, drf, dts, dtf


def _jvec(x, p):
    """Jet (or number) -> coefficient vector at order p."""
    if hasattr(x, "c"):
        c = np.asarray(x.c)
        if c.shape[0] - 1 < p:
            raise ValueError("input jet order %d < required %d" % (c.shape[0] - 1, p))
        I, Jj = _ij(p)
        return c[I, Jj]
    v = np.zeros(_nc(p), complex)
    v[0] = x
    return v


def _unpack(f):
    if isinstance(f, (tuple, list)) and len(f) == 3 and not hasattr(f, "h"):
        return f[0], complex(f[1]), f[2]
    return f.h, complex(f.W), f.m


# ----------------------------------------------------------------------------------------------- algebra context
class _Alg:
    def __init__(self, K, Ws, ms):
        self.K = K
        self.ns = len(Ws)
        self.nS = 1 << self.ns
        self.WS = np.array([sum((Ws[i] for i in range(self.ns) if S >> i & 1), 0j) for S in range(self.nS)])
        self.mS = np.array([sum((ms[i] for i in range(self.ns) if S >> i & 1), 0) for S in range(self.nS)], complex)
        self.height = bool(getattr(K, "height", False)) and np.any(self.WS != 0)
        self._hpM = {}

    # products -------------------------------------------------------------
    def mul(self, spec, A, B, p):
        X, Y, starts, _ = _ptab(self.ns, p)
        a, rest = spec.split(",")
        b, o = rest.split("->")
        P = np.einsum(a + "z," + b + "z->" + o + "z", A[..., X], B[..., Y])
        return np.add.reduceat(P, starts, axis=-1)

    def trunc(self, A, p_to):
        sh = A.shape[:-1]
        return A.reshape(sh + (self.nS, -1))[..., :_nc(p_to)].reshape(sh + (-1,))

    def _hp_matrix(self, p):
        if p not in self._hpM:
            hv = _jvec(self.K.hp, p)
            trip = _ptab(0, p)[3]
            Mx = np.zeros((_nc(p), _nc(p)), complex)
            for k1, k2, k in trip:
                Mx[k2, k] += hv[k1]
            self._hpM[p] = Mx
        return self._hpM[p]

    # partial derivative d_c : order p+1 -> order p --------------------------
    def d(self, A, c, p):
        sh = A.shape[:-1]
        A3 = A.reshape(sh + (self.nS, -1))
        ncp = _nc(p)
        if c == 0:
            out = (-1j * self.WS)[:, None] * A3[..., :ncp]
        elif c == 3:
            out = (1j * self.mS)[:, None] * A3[..., :ncp]
        elif c == 1:
            drs, drf, _, _ = _dtab(p)
            out = A3[..., drs] * drf
            if self.height:
                out = out + (1j * self.WS)[:, None] * (A3[..., :ncp] @ self._hp_matrix(p))
        else:
            _, _, dts, dtf = _dtab(p)
            out = A3[..., dts] * dtf
        return out.reshape(sh + (-1,))


def _curvature(K, comps, Ws, ms, n, full=False):
    """Exact Ricci and Einstein tensors of g0 + sum_S e^S h_S. comps: {S: 4x4 jets} (S >= 1).
    Returns (Ric, G) as arrays (4, 4, nS, nc(n)).  full=True (tests): returns (Ric, G, A, GI, Gam) with flattened last
    axis (nS * nc): Ric, G at order n, inverse metric GI and Gamma^a_bc at order n+1, A the algebra context."""
    A = _Alg(K, Ws, ms)
    nS = A.nS
    p2, p1 = n + 2, n + 1
    g = np.zeros((4, 4, nS, _nc(p2)), complex)
    for a in range(4):
        for b in range(4):
            g[a, b, 0] = _jvec(K.g[a][b], p2)
    for S, h in comps.items():
        if not 1 <= S < nS:
            raise ValueError("bad component %r" % S)
        for a in range(4):
            for b in range(4):
                g[a, b, S] = _jvec(h[a][b], p2)
    g = g.reshape(4, 4, -1)
    dg = np.stack([A.d(g, c, p1) for c in range(4)])                          # dg[c,a,b] = d_c g_ab   (order p1)
    Gam1 = 0.5 * (dg.transpose(1, 0, 2, 3) + dg.transpose(1, 2, 0, 3) - dg)   # Gamma_dbc
    # inverse metric: GI = g0^-1 - g0^-1 dg GI  (exact after ns iterations; dg nilpotent)
    gi0 = np.zeros((4, 4, nS, _nc(p1)), complex)
    for a in range(4):
        for b in range(4):
            gi0[a, b, 0] = _jvec(K.gi[a][b], p1)
    gi0 = gi0.reshape(4, 4, -1)
    dgm = A.trunc(g, p1).reshape(4, 4, nS, -1).copy()
    dgm[:, :, 0, :] = 0.0
    dgm = dgm.reshape(4, 4, -1)
    Ag = A.mul("ac,cb->ab", gi0, dgm, p1)
    GI = gi0
    for _ in range(A.ns):
        GI = gi0 - A.mul("ac,cb->ab", Ag, GI, p1)
    Gam = A.mul("ad,dbc->abc", GI, Gam1, p1)                                  # Gamma^a_bc (order p1)
    V = np.einsum("aabz->bz", Gam)                                            # Gamma^a_ab
    t1 = sum(A.d(Gam[a], a, n) for a in range(4))                             # d_a Gamma^a_bd
    dV = np.stack([A.d(V, c, n) for c in range(4)])                           # dV[d,b] = d_d Gamma^a_ab
    t2 = dV.transpose(1, 0, 2)
    Gn, Vn = A.trunc(Gam, n), A.trunc(V, n)
    t3 = A.mul("e,ebd->bd", Vn, Gn, n)
    t4 = A.mul("ade,eab->bd", Gn, Gn, n)
    Ric = t1 - t2 + t3 - t4
    Ric = 0.5 * (Ric + Ric.transpose(1, 0, 2))
    R = A.mul("bd,bd->", A.trunc(GI, n), Ric, n)
    G = Ric - 0.5 * A.mul("ab,->ab", A.trunc(g, n), R, n)
    if full:
        return Ric, G, A, GI, Gam
    return Ric.reshape(4, 4, nS, -1), G.reshape(4, 4, nS, -1)


def _to_jets(K, T, n):
    N = K.N
    I, Jj = _ij(n)
    out = [[None] * 4 for _ in range(4)]
    for a in range(4):
        for b in range(4):
            c = np.zeros((N + 1, N + 1), complex)
            c[I, Jj] = T[a, b]
            out[a][b] = J.Jet(c, N)
    return out


def _order(K, n):
    n = K.N - 2 if n is None else n
    if n < 0 or n > K.N - 2:
        raise ValueError("output order n must satisfy 0 <= n <= K.N - 2")
    return n


# ----------------------------------------------------------------------------------------------- public API
def einstein_coeffs(K, fields, extra=None, n=None, ricci=False):
    """All e-coefficients of G[g0 + sum_i e_i h_i + sum_{|S|>=2} e^S h_S] (e_i^2 = 0, up to 3 slots).
    fields: list of slot fields (h, W, m); extra: {S: h} for multi-slot metric components (their mode numbers are
    the sums over the slots in S). Returns {S: 4x4 jets} for every S (and Ricci too if ricci=True)."""
    n = _order(K, n)
    hs, Ws, ms = zip(*[_unpack(f) for f in fields])
    comps = {1 << i: hs[i] for i in range(len(hs))}
    if extra:
        comps.update(extra)
    Ric, G = _curvature(K, comps, list(Ws), list(ms), n)
    outG = {S: _to_jets(K, G[:, :, S], n) for S in range(1 << len(hs))}
    if ricci:
        return outG, {S: _to_jets(K, Ric[:, :, S], n) for S in range(1 << len(hs))}
    return outG


def _form(K, fields, n, k, which):
    n = _order(K, n)
    hs, Ws, ms = zip(*[_unpack(f) for f in fields])
    Ric, G = _curvature(K, {1 << i: hs[i] for i in range(len(hs))}, list(Ws), list(ms), n)
    T = (G if which == "G" else Ric)[:, :, (1 << len(hs)) - 1] / k
    return _to_jets(K, T, n)


def einstein3(K, f1, f2, f3, n=None):
    """G'''[h1,h2,h3] (symmetric trilinear, = 1/6 of the e1e2e3 coefficient). Mode (W1+W2+W3, m1+m2+m3)."""
    return _form(K, (f1, f2, f3), n, 6.0, "G")


def einstein2(K, f1, f2, n=None):
    """G''[h1,h2] (symmetric bilinear, general arguments; = second.einstein2 for vacuum h1, h2)."""
    return _form(K, (f1, f2), n, 2.0, "G")


def einstein1(K, f1, n=None):
    """G'[h1] (linearized Einstein tensor)."""
    return _form(K, (f1,), n, 1.0, "G")


def ricci3(K, f1, f2, f3, n=None):
    return _form(K, (f1, f2, f3), n, 6.0, "R")


def ricci2(K, f1, f2, n=None):
    """R''[h1,h2] (= second.ricci2, Wald 4.4.51 polarized)."""
    return _form(K, (f1, f2), n, 2.0, "R")


def ricci1(K, f1, n=None):
    return _form(K, (f1,), n, 1.0, "R")


def channel_source(K, x1, x2, x3, h23, h13, h12, n=None):
    """mixed channel source S = -2(G''[x1,h~23] + G''[x2,h~13] + G''[x3,h~12]) - 3 G'''[x1,x2,x3] in two algebra passes.
    x_i = (h, W, m) first-order fields; h~jk = 4x4 jets (or (h, W, m) with W = W_j + W_k checked) solving
    G'[h~jk] = -G''[x_j, x_k]. Mode of the result: (W1+W2+W3, m1+m2+m3)."""
    n = _order(K, n)
    hs, Ws, ms = zip(*[_unpack(f) for f in (x1, x2, x3)])
    tw = {}
    for S, f in ((6, h23), (5, h13), (3, h12)):
        if isinstance(f, (tuple, list)) and len(f) == 3:
            h, W, m = f
            i, j = [k for k in range(3) if S >> k & 1]
            if abs(complex(W) - (Ws[i] + Ws[j])) > 1e-12 * (1 + abs(W)) or m != ms[i] + ms[j]:
                raise ValueError("second-order field mode numbers do not match its parents")
            tw[S] = h
        elif hasattr(f, "h"):
            tw[S] = f.h
        else:
            tw[S] = f
    base = {1 << i: hs[i] for i in range(3)}
    _, G0 = _curvature(K, base, list(Ws), list(ms), n)
    base.update(tw)
    _, G1 = _curvature(K, base, list(Ws), list(ms), n)
    # e1e2e3 coefficients: G0 -> 6 G''';  G1 -> 6 G''' + 2 sum G''[x_i, h~_jk]
    return _to_jets(K, -G1[:, :, 7] + 0.5 * G0[:, :, 7], n)


def values(T):
    """Nested lists of jets -> numpy array of values."""
    if hasattr(T, "c"):
        return T.c[0, 0]
    return np.array([values(x) for x in T])


def coeffs(T, n):
    """Nested 4x4 jets -> array (4, 4, nc(n)) of Taylor coefficients up to order n (monomial order of _mons(n))."""
    return np.array([[_jvec(T[a][b], n) for b in range(4)] for a in range(4)])
