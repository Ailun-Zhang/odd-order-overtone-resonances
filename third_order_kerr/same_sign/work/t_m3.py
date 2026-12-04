"""Manufactured test M3: pure-gauge second-order field h2 = L_xi g with xi_a = Phi (dv)_a (regular at H+, outgoing at
scri, mode (W2, m2)), first-order ORG parent x.  Third-order source as in production, S3 = -2 G''[x, h2]; exact
third-order field h3 = L_xi x (since -2 G''[x, L_xi g] = G'[L_xi x] for vacuum x).  The solver must return the reduced
psi4 of L_xi x at scri.  Phi = P0(r) F(u) Y(th) with P0 ~ r^q at scri:
  q = -1 : xi = O(1/r) (like the ORG <-> Bondi map at second order) -> exact strain 0, no contact term;
  q =  0 : xi^u -> O(1) (time-dependent supertranslation-like shift) -> exact reduced psi4 != 0: here the reduced psi4
           is NOT the Bondi strain; the contact term -psi4_lin[L_xi x] would be needed (h2 is not asymptotically flat).
  qlog   : Phi ~ log r -> xi^u ~ log r, h2_ll ~ 1/r -> logarithmically divergent reduced psi4 (diagnostic).
Usage: python -B t_m3.py chi beta N nth case(q-1|q0|qlog) exch(m0|m4)"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import jets as J
import modes as M
import kerr_np as KN
import teuk as TK
import second as SE
import parents as PA
import third_solver as TS
from mode_data import get_mode


def setup(chi, exch):
    md0, md1 = get_mode(chi, 0), get_mode(chi, 1)
    if exch == "m0":      # spectator U+ (n=0), gauge field at w0 - conj(w1), m2 = 0
        return dict(spec=("U+", 0), W2=md0.w - np.conj(md1.w), m2=0, Yl=[(2, 1.0), (0, 0.5)])
    return dict(spec=("U-", 1), W2=2 * md0.w, m2=4, Yl=[(4, 1.0), (5, 0.4)])   # spectator U- (n=1), gauge at 2 w0


def xi_cov(K, chi, W2, m2, case, Yl):
    rp, rm = 1 + np.sqrt(1 - chi * chi), 1 - np.sqrt(1 - chi * chi)
    sig = (2 * rp * W2 - chi * m2) / (rp - rm)
    rj, thj = K.r, K.th
    q = -1 if case == "q-1" else 0
    P0 = J.exp((-1j * sig) * J.log(rj - rp) + (1j * sig + q + 2j * W2) * J.log(rj - rm) - 2j * W2 * J.log(rj))
    u = (rj - rp) / (rj - rm)
    F = 0.8 * J.exp(u * 0.3) * (1 + u * u * 0.2)
    if case == "qlog":
        F = F * J.log(rj)
    Y = J.Jet.const(0.0, K.N)
    for l, c in Yl:
        Y = Y + c * M.swsh_jet(0, l, m2, thj)
    Phi = P0 * F * Y
    a = chi
    Z = J.Jet.const(0.0, K.N)
    return [Phi, Phi * (rj * rj + a * a) / K.Del, Z, Z]          # xi_a = Phi dv,  dv = dt + (r^2+a^2)/Delta dr


def raise_vec(K, v):
    return [sum((K.gi[A][B] * v[B] for B in range(4) if not K._iszero(K.gi[A][B])), J.Jet.const(0.0, K.N)) for A in range(4)]


def lie(K, xi_up, Wx, mx, h, Wh, mh):
    """(L_xi h)_ab = xi^c d_c h_ab + h_cb d_a xi^c + h_ac d_b xi^c (each factor with its own mode numbers)."""
    Z = J.Jet.const(0.0, K.N)
    dxi = [[K._pd(xi_up[c], a, Wx, mx) for c in range(4)] for a in range(4)]     # dxi[a][c] = d_a xi^c
    out = [[Z] * 4 for _ in range(4)]
    for A in range(4):
        for B in range(A, 4):
            acc = Z
            for c in range(4):
                if not K._iszero(xi_up[c]):
                    acc = acc + xi_up[c] * K._pd(h[A][B], c, Wh, mh)
                if not K._iszero(h[c][B]):
                    acc = acc + h[c][B] * dxi[A][c]
                if not K._iszero(h[A][c]):
                    acc = acc + h[A][c] * dxi[B][c]
            out[A][B] = out[B][A] = acc
    return out


def fields(chi, r0, th0, N, case, exch):
    st = setup(chi, exch)
    name, n = st["spec"]
    md = get_mode(chi, n)
    K = KN.Kerr(chi, r0, th0, N, height=True)
    Kc = KN.Kerr(chi, r0, th0, N, conj=True, height=True)
    x, wx, mx = PA.four(md, K, Kc)[name]
    xi = raise_vec(K, xi_cov(K, chi, st["W2"], st["m2"], case, st["Yl"]))
    return K, x, wx, mx, xi, st


def Q_point(args):
    chi, r0, th0, case, exch = args
    K, x, wx, mx, xi, st = fields(chi, r0, th0, 6, case, exch)
    W2, m2 = st["W2"], st["m2"]
    g0 = [[K.g[A][B] for B in range(4)] for A in range(4)]
    h2 = lie(K, xi, W2, m2, g0, 0.0, 0)
    G2 = SE.einstein2(K, SE.Field(K, x, wx, mx), SE.Field(K, h2, W2, m2))
    W3, m3 = wx + W2, mx + m2
    T = [[v * (-2.0 / (8 * np.pi)) for v in row] for row in G2]
    T4 = TK.T4_np(K, T, W3, m3)
    return (K.Sig * 2 * (K.rho ** -4) * T4).val


def psi4_point(args):
    chi, r0, th0, case, exch = args
    K, x, wx, mx, xi, st = fields(chi, r0, th0, 5, case, exch)
    h3 = lie(K, xi, st["W2"], st["m2"], x, wx, mx)
    return TK.psi4_jet(K, h3, wx + st["W2"], mx + st["m2"]).val


def identity_check(chi, r0, th0, case, exch):
    """-2 G''[x, L_xi g] vs G'[L_xi x] at one point (all 4x4 components)."""
    K, x, wx, mx, xi, st = fields(chi, r0, th0, 6, case, exch)
    W2, m2 = st["W2"], st["m2"]
    g0 = [[K.g[A][B] for B in range(4)] for A in range(4)]
    h2 = lie(K, xi, W2, m2, g0, 0.0, 0)
    G2 = SE.einstein2(K, SE.Field(K, x, wx, mx), SE.Field(K, h2, W2, m2))
    h3 = lie(K, xi, W2, m2, x, wx, mx)
    G1, _ = TK.einstein1_jets(K, h3, wx + W2, mx + m2)
    a = np.array([[-2 * G2[A][B].val for B in range(4)] for A in range(4)])
    b = np.array([[G1[A][B].val for B in range(4)] for A in range(4)])
    return np.max(np.abs(a - b)) / np.max(np.abs(b))


def exact_H(chi, beta, case, exch, W3, m3, nth=20, lmax=6):
    x, wq = np.polynomial.legendre.leggauss(nth)
    th = np.arccos(x)
    rp = 1 + np.sqrt(1 - chi * chi)
    ts = [1 - 2e-4, 1 - 1e-4, 1 - 5e-5]
    rows, rs = [], []
    jobs = []
    for t in ts:
        r0 = 1 / ((1 / rp) * (1 - t) * np.exp(1j * np.radians(beta) * t))
        rs.append(r0)
        jobs += [(chi, r0, t0, case, exch) for t0 in th]
    with ProcessPoolExecutor(int(os.environ.get("CUBIC_WORKERS", "4"))) as ex:
        v = np.array(list(ex.map(psi4_point, jobs, chunksize=2))).reshape(len(ts), nth)
    V = v * np.array(rs)[:, None]
    A = np.array([[1, 1 / r0, 1 / r0 ** 2] for r0 in rs])
    c = np.linalg.solve(A, V)
    Hth = (2 / W3 ** 2) * 2 ** (2j * W3) * c[0]
    H = np.zeros(lmax + 1, complex)
    for L in range(2, lmax + 1):
        H[L] = 2 * np.pi * np.sum(wq * Hth * M.swsh_vals(-2, L, m3, th))
    raw = np.zeros(lmax + 1, complex)          # same projection of r psi4 at the largest radius (no extrapolation)
    for L in range(2, lmax + 1):
        raw[L] = 2 * np.pi * np.sum(wq * (2 / W3 ** 2) * 2 ** (2j * W3) * V[-1] * M.swsh_vals(-2, L, m3, th))
    return H, raw


def main():
    chi, beta, N, nth, case, exch = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
    st = setup(chi, exch)
    name, n = st["spec"]
    md = get_mode(chi, n)
    wx = md.w if name in ("U+", "B+") else md.wm
    mx = 2 if name in ("U+", "B+") else -2
    W3, m3 = wx + st["W2"], mx + st["m2"]
    print("M3 chi=%g beta=%g N=%d nth=%d case=%s exch=%s  W2=%s m2=%d  W3=%s m3=%d contour_ok=%s" %
          (chi, beta, N, nth, case, exch, np.round(st["W2"], 6), st["m2"], np.round(W3, 6), m3, TS.check_contour(W3, beta)), flush=True)
    print("  identity -2G''[x,L_xi g] = G'[L_xi x]: rel %.1e (r=4.3+1.2i, th=1.1)" % identity_check(chi, 4.3 + 1.2j, 1.1, case, exch), flush=True)
    gr = TS.Grid(chi, beta, N, nth)
    jobs = [(chi, r0, t0, case, exch) for r0 in gr.radii() for t0 in gr.th]
    with ProcessPoolExecutor(int(os.environ.get("CUBIC_WORKERS", "4"))) as ex:
        vals = list(ex.map(Q_point, jobs, chunksize=2))
    Q = np.array(vals).reshape(len(gr.radii()), len(gr.th))
    H, det = TS.solve(gr, W3, m3, Q, lmax=8, return_details=True)
    Hex, raw = exact_H(chi, beta, case, exch, W3, m3)
    for L in (2, 3, 4):
        print("  H_%d2 solver %s  exact(reduced psi4 of L_xi x) %s  |diff| %.2e" % (L, np.round(H[L], 10), np.round(Hex[L], 10), abs(H[L] - Hex[L])))
    print("  r psi4 at largest radius (no extrapolation) H_22 %s ; |g| outermost (l=2) %s ; dH_fit %.1e" %
          (np.round(raw[2], 8), np.array2string(det['gscri'][2][:, 0], precision=3), det['dH_fit'][0]))


if __name__ == "__main__":
    main()
