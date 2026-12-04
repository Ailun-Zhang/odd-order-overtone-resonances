"""Parent purification, overtone corrections and the fixed quadratic model of S12."""
from pathlib import Path
import json
import numpy as np
if __package__:
    from ._leaver import mixing
else:
    from _leaver import mixing

with Path(__file__).with_name("regression_coefficients.json").open(encoding="utf8") as stream:
    TH = {float(k): v for k, v in json.load(stream).items()}
USE_ZAAB = True

Z66_000 = {0.0: 0.0403443356 - 0.0065340106j, 0.4716: 0.0372919 - 0.0032857j, 0.6864: 0.0336179 - 0.0019736j, 0.692085: 0.0334905 - 0.0019453j, 0.7464: 0.0321721 - 0.0017011j, 0.8038: 0.030543 - 0.0015061j, 0.8578: 0.0287138 - 0.0014009j}

def interp_chi(table, chi):
    xs = np.array(sorted(table))
    ys = np.array([table[x] for x in xs])
    idx = np.argsort(abs(xs - chi))[:min(4, len(xs))]
    p = np.polyfit(xs[idx], ys[idx].real, len(idx) - 1)
    q = np.polyfit(xs[idx], ys[idx].imag, len(idx) - 1)
    return complex(np.polyval(p, chi), np.polyval(q, chi))

def z66_theory(chi):
    for c, v in Z66_000.items():
        if abs(c - chi) < 0.0002:
            return v
    return interp_chi(Z66_000, chi)

RHO33 = (1.65 - 0.241j) / (1.85 - 0.134j)

def lsq(y, msk, cols, return_resid=False):
    X = np.column_stack(cols)[msk]
    s = np.linalg.norm(X, axis=0)
    c, *_ = np.linalg.lstsq(X / s, y[msk], rcond=None)
    r = y[msk] - X / s @ c
    if return_resid:
        return (c / s, np.sqrt(np.mean(abs(r) ** 2)), r)
    return (c / s, np.sqrt(np.mean(abs(r) ** 2)))

R44_PAIRS = {0.0: (0.153122627 - 0.010443911j, 0.291764989 - 0.035903041j, 0.16020579 - 0.016336715j), 0.6864: (0.139869309 - 0.002777462j, 0.272667652 - 0.004359224j, 0.142576945 + 0.00329207j), 0.692085: (0.13961209 - 0.002734175j, 0.272231465 - 0.004139587j, 0.142248177 + 0.003395568j), 0.7464: (0.136929914 - 0.002373298j, 0.267647946 - 0.002208317j, 0.138866969 + 0.004227985j), 0.8038: (0.133561659 - 0.002123409j, 0.261832337 - 0.000603063j, 0.134756142 + 0.004718176j), 0.8578: (0.129697828 - 0.002063428j, 0.255127901 + 0.000294738j, 0.130252671 + 0.004661119j)}

def r44_pairs(chi):
    for c, v in R44_PAIRS.items():
        if abs(c - chi) < 0.0002:
            return v
    return tuple((interp_chi({c: v[i] for c, v in R44_PAIRS.items() if c > 0.5}, chi) for i in range(3)))

Z66_001_TH = {0.6864: 0.097645 - 0.004936j, 0.692085: 0.097309 - 0.004794j, 0.7464: 0.093797 - 0.003561j, 0.8038: 0.089401 - 0.002554j, 0.8578: 0.084424 - 0.001991j}

EPS001_PRED = {0.7464: -0.0283 + 0.0142j, 0.8038: -0.024 + 0.0195j, 0.8578: -0.0191 + 0.0236j}

Z66_011_TH = {0.6864: 0.0994197 - 0.0024196j}

Z66_002_TH = {0.6864: 0.0877948 - 0.0092417j}

OT2_MODE = 'all'

def eps_ot2(chi):
    c = 0.6864
    if OT2_MODE == 'none' or (OT2_MODE == 'own' and abs(chi - c) > 0.01):
        return (0j, 0j)
    z0 = z66_theory(c)
    return (Z66_011_TH[c] / (3 * z0) - 1, Z66_002_TH[c] / (3 * z0) - 1)

def eps001(chi):
    c = min(Z66_001_TH, key=lambda x: abs(x - chi))
    if abs(c - chi) <= 0.01:
        return Z66_001_TH[c] / (3 * z66_theory(c)) - 1
    c = min(EPS001_PRED, key=lambda x: abs(x - chi))
    return EPS001_PRED[c] if abs(c - chi) <= 0.01 else None

class Parents:

    def __init__(self, S, Nh22=7, t0h22=4.0, t0x=16.0):
        self.S = S
        h22, h32, h54 = (S.h(2, 2), S.h(3, 2), S.h(5, 4))
        c, _ = lsq(h22, S.mask(t0h22, 90), [S.e((2, 2, n)) for n in range(Nh22 + 1)] + [S.e((3, 2, 0))])
        self.A = c[:Nh22 + 1]
        self.a32 = c[-1]
        c, _ = lsq(h32, S.mask(t0x, 90), [S.e((3, 2, 0)), S.e((3, 2, 1)), S.e((2, 2, 0)), S.e((2, 2, 1))])
        self.B = c[:2]
        self.b = c[0] * S.e((3, 2, 0)) + c[1] * S.e((3, 2, 1))
        self.b0 = c[0] * S.e((3, 2, 0))
        c, _ = lsq(h54, S.mask(t0x, 90), [S.e((5, 4, 0)), S.e((5, 4, 1)), S.e((4, 4, 0)), S.e((4, 4, 1)), h22 ** 2])
        self.D = c[:2]
        self.R54 = c[4]
        self.d = c[0] * S.e((5, 4, 0)) + c[1] * S.e((5, 4, 1))
        self.d0 = c[0] * S.e((5, 4, 0))
        self.R00, self.R01, self.R11 = r44_pairs(S.chi)
        self.eps01 = self.R01 / (2 * self.R00) - 1
        self.eps11 = self.R11 / self.R00 - 1
        e0, e1 = (S.e((2, 2, 0)), S.e((2, 2, 1)))
        self.E01 = 2 * self.A[0] * self.A[1] * e0 * e1
        self.E11 = self.A[1] ** 2 * e1 * e1
        self.drv_common = self.R00 * h22 ** 2
        self.drv_ot = self.R00 * (h22 ** 2 + self.eps01 * self.E01 + self.eps11 * self.E11)

class Pure:

    def __init__(self, S, P, R44ab=None):
        h22, h44 = (S.h(2, 2), S.h(4, 4))
        nu = [mixing(3, 2, n, S.chi, S.W[3, 2, n])[2] for n in (0, 1)]
        mu = [mixing(5, 4, n, S.chi, S.W[5, 4, n])[4] for n in (0, 1)]
        self.nu, self.mu = (nu, mu)
        self.a = h22 - nu[0] * P.B[0] * S.e((3, 2, 0)) - nu[1] * P.B[1] * S.e((3, 2, 1))
        self.b, self.d = (P.b, P.d)
        drv = P.R00 * (self.a ** 2 + P.eps01 * P.E01 + P.eps11 * P.E11) + (R44ab * self.a * self.b if R44ab is not None else 0)
        self.c = h44 - drv - mu[0] * P.D[0] * S.e((5, 4, 0)) - mu[1] * P.D[1] * S.e((5, 4, 1))
        e = paper_eps001(S.chi) if S.edition == "paper" else eps001(S.chi)
        e11, e02 = (0j, 0j) if S.edition == "paper" else eps_ot2(S.chi)
        A = P.A
        e0, e1, e2 = (S.e((2, 2, 0)), S.e((2, 2, 1)), S.e((2, 2, 2)))
        self.X001 = 3 * A[0] ** 2 * A[1] * e0 ** 2 * e1
        self.X011 = 3 * A[0] * A[1] ** 2 * e0 * e1 ** 2
        self.X002 = 3 * A[0] ** 2 * A[2] * e0 ** 2 * e2
        self.eps = (e, e11, e02)
        self.T3 = self.a ** 3 + (e * self.X001 if e is not None else 0) + e11 * self.X011 + e02 * self.X002

def theory(chi, tol=0.002):
    c = min(TH, key=lambda x: abs(x - chi))
    return TH[c] if abs(c - chi) <= tol else None

def setup(S):
    P = Parents(S)
    e = S.e
    th = theory(S.chi)
    if th is not None:
        cx = lambda v: complex(*v)
        q00 = cx(th['Q00'])
        U = Pure(S, P, cx(th['RAB00']))
        C, _ = lsq(U.c, S.mask(8, 90), [e((4, 4, n)) for n in range(5)])

        Tq = U.a * U.c
        for k, v in th.get('pairs', {}).items():
            n, m = (int(x) for x in k.split(','))
            Tq = Tq + (cx(v) / q00 - 1) * P.A[n] * C[m] * e((2, 2, n)) * e((4, 4, m))
        y = S.h(6, 6) - cx(th['QAD']) * U.a * U.d - cx(th['QBC']) * U.b * U.c
        if 'ZAAB' in th and USE_ZAAB:
            y = y - cx(th['ZAAB']) * U.a ** 2 * U.b
        return (y, Tq + (RHO33 * S.h(3, 3) ** 2 if S.odd else 0), U.T3, q00)
    raise ValueError("No measured set of fixed quadratic coefficients for this spin")


def paper_reference(chi):
    """Theory grid used to form the ratios in the quoted regression."""
    nodes = (0.0, 0.4716, 0.692085, 0.7464, 0.8038, 0.8578)
    for c in nodes:
        if abs(chi - c) < 2e-4:
            return Z66_000[c]
    return interp_chi({c: Z66_000[c] for c in nodes}, chi)

PAPER_Z001 = {0.692085: 0.097309 - 0.004794j}
PAPER_PREDICTION = {0.7464: -0.0283 + 0.0142j, 0.8038: -0.024 + 0.0195j, 0.8578: -0.0191 + 0.0236j}

def paper_eps001(chi):
    c = min(PAPER_Z001, key=lambda x: abs(x - chi))
    if abs(c - chi) <= 0.01:
        return PAPER_Z001[c] / (3 * paper_reference(c)) - 1
    c = min(PAPER_PREDICTION, key=lambda x: abs(x - chi))
    return PAPER_PREDICTION[c] if abs(c - chi) <= 0.01 else None
