'T radial.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import numpy as np
from pathlib import Path
sys.dont_write_bytecode = True
RADIAL_DIR = (_RELEASE_ROOT / 'third_order_schwarzschild/radial') / "work" / "einstein"
sys.path.insert(1, str(RADIAL_DIR))
import curvature as CV                 # radial
import projections as PJ               # radial
import radial as RD                    # radial
import jets as J
import kerr_np as KN
import third as T3
from common import CHI, parents


def jets_to_arrays(h, W, m):
    """4x4 jets of a mode field at t = phi = 0 (no height factor) -> radial (value, grad, hess) with n = 1."""
    v = np.zeros((1, 4, 4), complex); g = np.zeros((1, 4, 4, 4), complex); H = np.zeros((1, 4, 4, 4, 4), complex)
    kt, kp = -1j * W, 1j * m
    for a in range(4):
        for b in range(4):
            c = h[a][b].c
            v0 = c[0, 0]
            d = [kt * v0, c[1, 0], c[0, 1], kp * v0]
            dd = np.zeros((4, 4), complex)
            dd[1, 1], dd[1, 2], dd[2, 2] = 2 * c[2, 0], c[1, 1], 2 * c[0, 2]
            dd[2, 1] = dd[1, 2]
            for j in range(4):
                dd[0, j] += kt * d[j] if j != 0 else kt * kt * v0
                dd[3, j] += kp * d[j] if j != 3 else kp * kp * v0
            dd[1, 0], dd[2, 0], dd[1, 3], dd[2, 3] = dd[0, 1], dd[0, 2], dd[3, 1], dd[3, 2]
            v[0, a, b] = v0; g[0, :, a, b] = d; H[0, :, :, a, b] = dd
    return v, g, H


def d1():
    print("d1: chi=0, radial RW-gauge polar parent (OMEGA=%s)" % RD.OMEGA)
    import sympy as sp
    yl = PJ.angular_jet(PJ.ylm(2, 2))
    worst = {}
    for r0 in (2.3, 4.0, 8.0, 15.0):
        u, _ = PJ.quadrature(12)
        G12 = PJ.tensor_coefficients(r0, 12, 40, cubic=True)
        rad = RD.rw_radial(r0, 40)                                    # rows htt, htr, hrr, r^2 K: (val, dr, drr)
        for iu in range(len(u)):
            th0 = np.arccos(u[iu])
            K = KN.Kerr(0.0, r0, th0, 2, height=False)
            cY = yl(u[iu])[0] / (1 - u[iu] ** 2)                       # Y22 = cY sin^2(th) at phi = 0
            Y = cY * J.sin(K.th) * J.sin(K.th)
            R = [J.Jet.from_1d([x[0], x[1], x[2] / 2], 0, 2) for x in rad]
            Z = J.Jet.const(0.0, 2)
            h = [[Z] * 4 for _ in range(4)]
            h[0][0] = -R[0] * Y; h[0][1] = h[1][0] = -R[1] * Y; h[1][1] = -R[2] * Y
            h[2][2] = -R[3] * Y; h[3][3] = -R[3] * Y * J.sin(K.th) * J.sin(K.th)
            hb = [[x.conj() for x in row] for row in h]
            f, fb = (h, RD.OMEGA, 2), (hb, -np.conj(RD.OMEGA), -2)
            ours = {(2, 1): 3 * T3.values(T3.einstein3(K, f, f, fb, n=0)),
                    (1, 1): 2 * T3.values(T3.einstein2(K, f, fb, n=0)),
                    (2, 0): T3.values(T3.einstein2(K, f, f, n=0))}
            Jc = np.diag([1, 1, -1 / np.sin(th0), 1])                  # d th / d u
            for key, A in ours.items():
                Au = Jc.T @ A @ Jc
                B = G12[key][iu]
                e = np.abs(Au - B).max() / np.abs(B).max()
                worst[key] = max(worst.get(key, 0), e)
        print("   r=%.1f: max rel diff over 12 u nodes  [a^2b]=3G''' %.1e  [ab]=2G'' %.1e  [a^2]=G'' %.1e   (|[a^2b]| %.2e)"
              % (r0, worst[(2, 1)], worst[(1, 1)], worst[(2, 0)], np.abs(G12[(2, 1)]).max()), flush=True)
        worst = {}


def d2():
    print("d2: radial engine with the chi=0.692085 (and 0) ORG parents, BL th chart")
    for chi, r0, th0 in [(CHI, 3.0, 1.0), (CHI, 7.0, 2.3), (CHI, 2.2 * np.exp(1j * np.radians(50)), 1.4), (0.0, 4.0, 0.8)]:
        K, par = parents(chi, r0, th0, N=6, height=False)
        g0 = jets_to_arrays(K.g, 0.0, 0)
        add = lambda x, y: ([[x[0][a][b] + y[0][a][b] for b in range(4)] for a in range(4)], x[1], x[2])
        E, Eb = add(par["U+"], par["B+"]), add(par["U-"], par["B-"])
        cases = [("E,E,Ebar", E, Eb), ("U+,U+,B-", par["U+"], par["B-"]), ("B+,B+,U-", par["B+"], par["U-"]),
                 ("U+,U+,U-", par["U+"], par["U-"])]
        out = []
        for lab, f1, f2 in cases:
            met = {CV.ZERO: g0, (1, 0): jets_to_arrays(*f1), (0, 1): jets_to_arrays(*f2)}
            G = CV.einstein(met)
            A3 = 3 * T3.values(T3.einstein3(K, f1, f1, f2, n=0))
            A2 = 2 * T3.values(T3.einstein2(K, f1, f2, n=0))
            e3 = np.abs(A3 - G[(2, 1)][0]).max() / max(np.abs(G[(2, 1)][0]).max(), 1e-300)
            e2 = np.abs(A2 - G[(1, 1)][0]).max() / np.abs(G[(1, 1)][0]).max()
            out.append("%s: 3G''' %.1e (|.| %.1e), 2G'' %.1e" % (lab, e3, np.abs(G[(2, 1)][0]).max(), e2))
        print("   chi=%.6f r=%s th=%.2f  " % (chi, np.round(r0, 3), th0) + " | ".join(out), flush=True)


if __name__ == "__main__":
    d1()
    d2()
