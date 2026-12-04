'chi -> 0 check: Martel-Poisson gauge invariants of the ORG parent U+ + B+ versus the RW-gauge polar metric of the\nRWZ code (helicity/work/einstein/radial.py, unit spherical strain), and the axial invariant (must vanish).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import importlib.util
from pathlib import Path
import numpy as np
import jets as J
import modes as M
import kerr_np as KN
import parents as PA

HELICITY_DIR = (_RELEASE_ROOT / 'third_order_schwarzschild/helicity') / "work" / "einstein" / "radial.py"
spec = importlib.util.spec_from_file_location("rwz_radial", HELICITY_DIR)
RW = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RW)


def normalize(md, chi, r0=4.0, th0=1.0, N=5):
    K = KN.Kerr(chi, r0, th0, N)
    U = PA.weyl(K, md.Uplus(K), md.w, md.m)
    B = PA.weyl(K, md.Bplus(K), md.w, md.m)
    K4 = U['W4'] / md.teuk4(K).val
    Rm = M.radial_jet(md.w, chi, -2, md.m, md.an_m, K.r).val
    Sp = M.spheroidal_jet(2, md.m, md.lsp, md.bp, K.th).val
    K4p = B['W4p'] / ((K.rho.conj() ** 4).val * Rm * Sp)
    b2m = md.bm[list(md.lsm).index(2)]
    b2p = md.bp[list(md.lsp).index(2)]
    w = md.w
    md.cU = -4 * w * w / (K4 * md.sum_m * b2m)
    md.cB = -4 * w * w / (K4p * md.sum_m * b2p)
    return K4, K4p


def polar_axial(K, h, w, m, l=2):
    """MP decomposition at one point (signature -+++ input h). Returns jets of (h_ab, j_a, K, G) and (h_a, h2)."""
    th = K.th
    Y = M.swsh_jet(0, l, m, th)
    Yp = Y.dth()
    Ypp = Yp.dth()
    s, c = K.sin, K.cos
    cot = c / s
    im = 1j * m
    # tensor harmonics (phi factor implicit)
    Ytt = Ypp + (l * (l + 1) / 2) * Y
    Ytp = im * (Yp - cot * Y)
    Ypq = (im * im) * Y + s * c * Yp + (l * (l + 1) / 2) * s * s * Y
    DtDp = im * (Yp - cot * Y)
    DpDp = (im * im) * Y + s * c * Yp
    DtDt = Ypp
    Xtt = -(1 / s) * DtDp
    Xpp = s * DtDp
    Xtp = -0.5 * ((1 / s) * DpDp - s * DtDt)
    # vector harmonics
    Yth, Yph = Yp, im * Y
    Xth, Xph = -(1 / s) * (im * Y), s * Yp
    r2 = K.r * K.r
    # solve angular block for (Kp, G, h2):  [r2 Y, r2 Ytt, Xtt; 0, r2 Ytp, Xtp; r2 s^2 Y, r2 Ypq, Xpp]
    A = [[r2 * Y, r2 * Ytt, Xtt], [J.Jet.const(0.0, K.N), r2 * Ytp, Xtp], [r2 * s * s * Y, r2 * Ypq, Xpp]]
    rhs = [h[2][2], h[2][3], h[3][3]]
    def det3(Mx):
        return (Mx[0][0] * (Mx[1][1] * Mx[2][2] - Mx[1][2] * Mx[2][1])
                - Mx[0][1] * (Mx[1][0] * Mx[2][2] - Mx[1][2] * Mx[2][0])
                + Mx[0][2] * (Mx[1][0] * Mx[2][1] - Mx[1][1] * Mx[2][0]))
    D = det3(A)
    sol = []
    for k in range(3):
        Ak = [[rhs[i] if j == k else A[i][j] for j in range(3)] for i in range(3)]
        sol.append(det3(Ak) / D)
    Kp, G, h2 = sol
    # vector blocks: h_aB = j_a Y_B + h_a X_B
    det2 = Yth * Xph - Xth * Yph
    ja, ha = [], []
    for a in (0, 1):
        ja.append((h[a][2] * Xph - Xth * h[a][3]) / det2)
        ha.append((Yth * h[a][3] - h[a][2] * Yph) / det2)
    hab = [[h[0][0] / Y, h[0][1] / Y], [h[1][0] / Y, h[1][1] / Y]]
    return hab, ja, Kp, G, ha, h2


def invariants(K, hab, ja, Kp, G, ha, h2, w, l=2):
    r = K.r
    f = 1 - 2 / r
    fp = 2 / (r * r)
    dt = lambda X: X * (-1j * w)
    dr = lambda X: X.dr()
    eps = [ja[0] - 0.5 * r * r * dt(G), ja[1] - 0.5 * r * r * dr(G)]
    nab_tt = dt(eps[0]) - (f * fp / 2) * eps[1]
    nab_tr = dt(eps[1]) - (fp / (2 * f)) * eps[0]
    nab_rt = dr(eps[0]) - (fp / (2 * f)) * eps[0]
    nab_rr = dr(eps[1]) + (fp / (2 * f)) * eps[1]
    htt = hab[0][0] - 2 * nab_tt
    htr = hab[0][1] - nab_tr - nab_rt
    hrr = hab[1][1] - 2 * nab_rr
    Kt = Kp + 0.5 * l * (l + 1) * G - (2 / r) * f * eps[1]
    # axial invariant h~_a = h_a - (1/2) d_a h2 + (1/r) r_a h2, r_a = (0, 1)
    hta = ha[0] - 0.5 * dt(h2)
    hra = ha[1] - 0.5 * dr(h2) + h2 / r
    return htt, htr, hrr, Kt, hta, hra


if __name__ == "__main__":
    chi = 0.0
    w0, A, ls, b = M.qnm(chi, 2, 2, 0, -2, 0.37 - 0.09j)
    print("w0 (this code) =", w0, " RWZ OMEGA =", RW.OMEGA, " diff %.1e" % abs(w0 - RW.OMEGA))
    md = PA.Mode(chi, w0)
    K4, K4p = normalize(md, chi)
    print("K4 =", K4, " K4p =", K4p, " cU =", md.cU, " cB =", md.cB)
    N = 6
    worst = 0
    for (r0, th0) in [(2.6, 0.8), (4.0, 1.3), (7.5, 2.0), (12.0, 0.5)]:
        K = KN.Kerr(chi, r0, th0, N)
        U = md.Uplus(K)
        B = md.Bplus(K)
        h = [[-(U[a][b] + B[a][b]) for b in range(4)] for a in range(4)]   # (+---) -> (-+++)
        parts = polar_axial(K, h, w0, 2)
        htt, htr, hrr, Kt, hta, hra = invariants(K, *parts, w0)
        ref = RW.rw_radial(r0)          # rows: h_tt, h_tr, h_rr, r^2 K ; cols: value, d/dr, d2/dr2
        mine = np.array([htt.val, htr.val, hrr.val, Kt.val * r0 * r0])
        refv = ref[:, 0]
        rel = np.abs(mine - refv) / np.abs(refv)
        # pure l=2 check: theta-derivatives of extracted radial functions
        thdep = max(abs(x.c[0, 1]) / max(abs(x.c[0, 0]), 1e-300) for x in (htt, hrr, Kt))
        ax = max(abs(hta.val), abs(hra.val)) / np.abs(refv).max()
        worst = max(worst, rel.max())
        print("r=%.1f th=%.1f  rel diff (htt,htr,hrr,r2K) = %s   d_theta/val %.1e   axial/polar %.1e" % (r0, th0, np.array2string(rel, precision=2), thdep, ax))
        print("      mine:", np.array2string(mine, precision=10), "\n      RWZ :", np.array2string(refv, precision=10))
    print("worst relative difference %.2e" % worst)
