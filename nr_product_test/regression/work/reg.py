'Regression engine of regression: parents, product templates, theory couplings of overtone pairs, and the models for h44 and h66.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from common import *  # noqa: F401,F403

# Table S33. Each spin maps to (R44_00, R44_01, R44_11).
R44_PAIRS = {
    0.0: (0.153122627 - 0.010443911j, 0.291764989 - 0.035903041j, 0.160205790 - 0.016336715j),
    0.6864: (0.139869309 - 0.002777462j, 0.272667652 - 0.004359224j, 0.142576945 + 0.003292070j),
    0.692085: (0.139612090 - 0.002734175j, 0.272231465 - 0.004139587j, 0.142248177 + 0.003395568j),
    0.7464: (0.136929914 - 0.002373298j, 0.267647946 - 0.002208317j, 0.138866969 + 0.004227985j),
    0.8038: (0.133561659 - 0.002123409j, 0.261832337 - 0.000603063j, 0.134756142 + 0.004718176j),
    0.8578: (0.129697828 - 0.002063428j, 0.255127901 + 0.000294738j, 0.130252671 + 0.004661119j),
}


def r44_pairs(chi):
    """(R00, R01, R11) at spin chi: tabulated value within 2e-4, else interpolation of each entry in chi."""
    for c, v in R44_PAIRS.items():
        if abs(c - chi) < 2e-4:
            return v
    return tuple(interp_chi({c: v[i] for c, v in R44_PAIRS.items() if c > 0.5}, chi) for i in range(3))


class Parents:
    """Derived parent content of one simulation (computed once)."""

    def __init__(self, S, Nh22=7, t0h22=4.0, t0x=16.0):
        self.S = S
        h22, h32, h54 = S.h(2, 2), S.h(3, 2), S.h(5, 4)
        c, _ = lsq(h22, S.mask(t0h22, 90), [S.e((2, 2, n)) for n in range(Nh22 + 1)] + [S.e((3, 2, 0))])
        self.A = c[:Nh22 + 1]; self.a32 = c[-1]
        c, _ = lsq(h32, S.mask(t0x, 90), [S.e((3, 2, 0)), S.e((3, 2, 1)), S.e((2, 2, 0)), S.e((2, 2, 1))])
        self.B = c[:2]
        self.b = c[0] * S.e((3, 2, 0)) + c[1] * S.e((3, 2, 1)); self.b0 = c[0] * S.e((3, 2, 0))
        c, _ = lsq(h54, S.mask(t0x, 90), [S.e((5, 4, 0)), S.e((5, 4, 1)), S.e((4, 4, 0)), S.e((4, 4, 1)), h22 ** 2])
        self.D = c[:2]; self.R54 = c[4]
        self.d = c[0] * S.e((5, 4, 0)) + c[1] * S.e((5, 4, 1)); self.d0 = c[0] * S.e((5, 4, 0))
        self.R00, self.R01, self.R11 = r44_pairs(S.chi)
        self.eps01 = self.R01 / (2 * self.R00) - 1; self.eps11 = self.R11 / self.R00 - 1
        e0, e1 = S.e((2, 2, 0)), S.e((2, 2, 1))
        self.E01 = 2 * self.A[0] * self.A[1] * e0 * e1; self.E11 = self.A[1] ** 2 * e1 * e1
        # driven (4,4) content: common-coupling and overtone-corrected (first-overtone pairs)
        self.drv_common = self.R00 * h22 ** 2
        self.drv_ot = self.R00 * (h22 ** 2 + self.eps01 * self.E01 + self.eps11 * self.E11)


def cols44(S, P, N4, model):
    """Design columns for h44; the LAST column is the h22^2-type template whose coefficient is R44."""
    lin = [S.e((4, 4, n)) for n in range(N4 + 1)] + [S.e((5, 4, 0))]
    h22 = S.h(2, 2)
    tmpl = h22 ** 2 + (P.eps01 * P.E01 + P.eps11 * P.E11 if "ot" in model else 0)
    extra = []
    if "ab0" in model:
        extra.append(h22 * P.b0 / P.B[0])
    elif "ab" in model:
        extra.append(h22 * P.b)
    return lin + extra + [tmpl]


def fit44(S, P, t0, N4, model, T=70.0, y=None):
    y = S.h(4, 4) if y is None else y
    c, rms = lsq(y, S.mask(t0, T), cols44(S, P, N4, model))
    return c, rms


# ---------------------------------------------------------------------------------------------------------------------
# third order: h66
# ---------------------------------------------------------------------------------------------------------------------
# Coefficients of A0^2 A1 include the multinomial factor 3. The absolute errors range from 1e-5 to 3e-5.
Z66_001_TH = {0.6864: 0.097645 - 0.004936j, 0.692085: 0.097309 - 0.004794j, 0.7464: 0.093797 - 0.003561j,
              0.8038: 0.089401 - 0.002554j, 0.8578: 0.084424 - 0.001991j}
# Relative correction eps001 = Z66_001/(3 Z66_000) - 1 estimated from the second-order couplings.
EPS001_PRED = {0.7464: -0.0283 + 0.0142j, 0.8038: -0.0240 + 0.0195j, 0.8578: -0.0191 + 0.0236j}
# At chi = 0.6864, the coefficients of A0 A1^2 and A0^2 A2 include the factor 3 and have absolute errors of 3e-4.
Z66_011_TH = {0.6864: 0.0994197 - 0.0024196j}
Z66_002_TH = {0.6864: 0.0877948 - 0.0092417j}
# In the S12 sensitivity test, "all" applies the relative (011) and (002) corrections at 0.6864 to each spin.
# "own" restricts them to chi_f within 0.01 of 0.6864. "none" omits them.
OT2_MODE = "all"


def eps_ot2(chi):
    """(eps011, eps002) = (Z66_011, Z66_002)/(3 Z66_000) - 1, evaluated at chi = 0.6864."""
    c = 0.6864
    if OT2_MODE == "none" or (OT2_MODE == "own" and abs(chi - c) > 0.01):
        return 0j, 0j
    z0 = z66_theory(c)
    return Z66_011_TH[c] / (3 * z0) - 1, Z66_002_TH[c] / (3 * z0) - 1


def eps001(chi):
    """Relative correction Z66_001/(3 Z66_000) - 1. Use a measured coupling within 0.01 in spin, then the estimate from the second-order couplings in the same spin window."""
    c = min(Z66_001_TH, key=lambda x: abs(x - chi))
    if abs(c - chi) <= 0.01:
        return Z66_001_TH[c] / (3 * z66_theory(c)) - 1
    c = min(EPS001_PRED, key=lambda x: abs(x - chi))
    return EPS001_PRED[c] if abs(c - chi) <= 0.01 else None


def cols66(S, P, N6, model, r44="ot"):
    """Design columns for h66.  LAST column: the h22^3-type template (coefficient = Z66, the total cubic coefficient,
    because the quadratic column uses the LINEAR (4,4) content c(t) = h44 - driven part).
    model flags (joined by '+'): base | ad | bc | aab | l761 | q33 | ot3
      ad  : h22 d(t)          product with the (5,4,n) parent           (free coupling)
      bc  : b(t) c(t)         product of the (3,2,n) and (4,4,n) parents (free coupling)
      aab : h22^2 b(t)        cubic product with one (3,2,n) leg         (free coupling)
      l761: linear (7,6,1);   q33: free h33^2 column (odd-m runs; otherwise harmonic_content's fixed ratio is added to the quadratic column)
      ot3 : cubic template h22^3 + eps001 3 A0^2 A1 e0^2 e1 (theory Z66_001)
    Quadratic (4,4) option: 'ot' (theory R00 with first-overtone pair couplings), 'th' (theory R00, common coupling)."""
    fl = set(model.split("+"))
    h22, h44, h33 = S.h(2, 2), S.h(4, 4), S.h(3, 3)
    c = h44 - (P.drv_ot if r44 == "ot" else P.drv_common)
    lin = ([S.e((6, 6, n)) for n in range(N6 + 1)] + [S.e((7, 6, 0)), S.one] + ([S.e((7, 6, 1))] if "l761" in fl else [])
           + ([S.e((8, 6, 0))] if "l860" in fl else []))
    quad = h22 * c
    extra = []
    if S.odd:
        if "q33" in fl:
            extra.append(h33 ** 2)
        else:
            quad = quad + RHO33 * h33 ** 2
    if "ad" in fl:
        extra.append(h22 * P.d)
    if "bc" in fl:
        extra.append(P.b * c)
    if "aab" in fl:
        extra.append(h22 ** 2 * P.b)
    cub = h22 ** 3
    if "ot3" in fl:
        e = eps001(S.chi)
        if e is not None:
            cub = cub + e * 3 * P.A[0] ** 2 * P.A[1] * S.e((2, 2, 0)) ** 2 * S.e((2, 2, 1))
    return lin + [quad] + extra + [cub]


def zrow(S, P, t0, N6, model, T=70.0, r44="ot"):
    """Row vector w (on the masked samples) with Z66_est = w . y[mask]; also the mask and the condition number."""
    msk = S.mask(t0, T)
    X = np.column_stack(cols66(S, P, N6, model, r44))[msk]; s = np.linalg.norm(X, axis=0)
    U, sv, Vh = np.linalg.svd(X / s, full_matrices=False)
    pinv = (Vh.conj().T / sv) @ U.conj().T
    return pinv[-1] / s[-1], msk, sv[0] / sv[-1]


def fit66(S, P, t0, N6, model, T=70.0, r44="ot", y=None):
    y = S.h(6, 6) if y is None else y
    c, rms = lsq(y, S.mask(t0, T), cols66(S, P, N6, model, r44))
    return c, rms


# ---------------------------------------------------------------------------------------------------------------------
# estimator G: theory-completed regression (couplings of products with other linear parents from same_sign)
# ---------------------------------------------------------------------------------------------------------------------
from qnm_leaver import mixing  # noqa: E402


class Pure:
    """Purified parents: copies of neighbouring-l QNMs removed with the computed mixing coefficients."""

    def __init__(self, S, P, R44ab=None):
        h22, h44 = S.h(2, 2), S.h(4, 4)
        nu = [mixing(3, 2, n, S.chi, S.W[(3, 2, n)])[2] for n in (0, 1)]          # (2,2) content of (3,2,n)
        mu = [mixing(5, 4, n, S.chi, S.W[(5, 4, n)])[4] for n in (0, 1)]          # (4,4) content of (5,4,n)
        self.nu, self.mu = nu, mu
        self.a = h22 - nu[0] * P.B[0] * S.e((3, 2, 0)) - nu[1] * P.B[1] * S.e((3, 2, 1))
        self.b, self.d = P.b, P.d
        drv = P.R00 * (self.a ** 2 + P.eps01 * P.E01 + P.eps11 * P.E11) + (R44ab * self.a * self.b if R44ab is not None else 0)
        self.c = h44 - drv - mu[0] * P.D[0] * S.e((5, 4, 0)) - mu[1] * P.D[1] * S.e((5, 4, 1))
        # cubic template: cube of the purified h22 plus theory corrections of the overtone products (001), (011), (002)
        e = eps001(S.chi); e11, e02 = eps_ot2(S.chi); A = P.A
        e0, e1, e2 = S.e((2, 2, 0)), S.e((2, 2, 1)), S.e((2, 2, 2))
        self.X001 = 3 * A[0] ** 2 * A[1] * e0 ** 2 * e1; self.X011 = 3 * A[0] * A[1] ** 2 * e0 * e1 ** 2; self.X002 = 3 * A[0] ** 2 * A[2] * e0 ** 2 * e2
        self.eps = (e, e11, e02)
        self.T3 = self.a ** 3 + (e * self.X001 if e is not None else 0) + e11 * self.X011 + e02 * self.X002


def fitG(S, U, t0, N6, Qad, Qbc, Q=None, Zaab=None, T=70.0):
    """Estimator G1 (Q free) or G0 (Q given).  Returns (Z66, fitted or given Q, rms)."""
    h66, h33 = S.h(6, 6), S.h(3, 3)
    y = h66 - Qad * U.a * U.d - Qbc * U.b * U.c - (Zaab * U.a ** 2 * U.b if Zaab is not None else 0)
    lin = [S.e((6, 6, n)) for n in range(N6 + 1)] + [S.e((7, 6, 0)), S.one]
    quad = U.a * U.c + (RHO33 * h33 ** 2 if S.odd else 0)
    if Q is None:
        c, rms = lsq(y, S.mask(t0, T), lin + [quad, U.T3]); return c[-1], c[-2], rms
    c, rms = lsq(y - Q * quad, S.mask(t0, T), lin + [U.T3]); return c[-1], Q, rms
