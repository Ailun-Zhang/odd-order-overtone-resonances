'S14 sensitivity.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import s11_lin66 as L
from s11_lin66 import *  # noqa: F401,F403
W0 = {"0001": 10, "0005": 10, "0006": 10, "0007": 10, "0305": 8, "0002": 10, "0003": 12, "0004": 14}


def est(S, y, Tq, T3, q00, t0s, M6=1):
    zt = z66_theory(S.chi); e = S.e; v = []
    for N6 in (3, 4, 5):
        lin = [e((6, 6, n)) for n in range(N6 + 1)] + [e((7, 6, n)) for n in range(M6 + 1)] + [S.one]
        v += [lsq(y - q00 * Tq, S.mask(t0), lin + [T3])[0][-1] / zt for t0 in t0s]
    v = np.array(v); md = complex(np.median(v.real), np.median(v.imag)); lo, hi = np.percentile(abs(v), [16, 84]); pl, ph = np.percentile(ang(v), [16, 84])
    return md, (hi - lo) / 2, (ph - pl) / 2


for name in sys.argv[1:] or ["0001", "0002", "0003", "0004"]:
    S = Sim(name); t0s = list(range(W0[name] - 2, W0[name] + 11, 2)); zt = z66_theory(S.chi); e = S.e
    y, Tq, T3, q00 = L.setup(S); U, P = L.setup.U, L.setup.P; e1c, e11, e02 = U.eps; A = P.A
    print(f"== {name} chi_f {S.chi:.4f}: eps001 {e1c.real:+.4f}{e1c.imag:+.4f}i  eps011 {e11.real:+.4f}{e11.imag:+.4f}i  eps002 {e02.real:+.4f}{e02.imag:+.4f}i;"
          f"  A0 {fmt(A[0])} A1 {fmt(A[1])} A2 {fmt(A[2])}")
    V = {"V0 a^3 only          ": U.a ** 3, "V1 + (001)           ": U.a ** 3 + e1c * U.X001, "V2 + (001)+(011)     ": U.a ** 3 + e1c * U.X001 + e11 * U.X011,
         "V3 FINAL (+(002))    ": T3}
    P8 = Parents(S, t0h22=8.0); A8 = P8.A; e0, e1, e2 = e((2, 2, 0)), e((2, 2, 1)), e((2, 2, 2))
    V["V4 FINAL, A_n at 8 M "] = U.a ** 3 + e1c * 3 * A8[0] ** 2 * A8[1] * e0 ** 2 * e1 + e11 * 3 * A8[0] * A8[1] ** 2 * e0 * e1 ** 2 + e02 * 3 * A8[0] ** 2 * A8[2] * e0 ** 2 * e2
    ref = None
    for lab, T in V.items():
        md, hm, hp = est(S, y, Tq, T, q00, t0s); s = f"   {lab}: ratio {abs(md):.4f}, dphase {ang(md):+.2f} deg; half-spreads {100*hm:.2f}%, {hp:.2f} deg"
        if name == "0001":
            lin = [e((6, 6, n)) for n in range(5)] + [e((7, 6, 0)), e((7, 6, 1)), S.one]
            s += "; rms at t0 = 8: Kerr fixed %.3e, free %.3e" % (lsq(y - q00 * Tq - zt * T, S.mask(8), lin)[1], lsq(y - q00 * Tq, S.mask(8), lin + [T])[1])
        if lab.startswith("V4"):
            s += f"   (A2 at 8 M: {fmt(A8[2])})"
        print(s)
        ref = md if lab.startswith("V3") else ref
    X = {"(012)": 6 * A[0] * A[1] * A[2] * e0 * e1 * e2, "(111)": A[1] ** 3 * e1 ** 3, "fifth order |a|^2 a^3": abs(U.a) ** 2 * U.a ** 3}
    out = []
    for lab, x in X.items():
        d = (est(S, y, Tq, T3 + 0.05 * x, q00, t0s)[0] - ref) / 0.05 / ref
        out.append(f"{lab}: {d.real:+.3f}{d.imag:+.3f}i")
    print("   relative shift of the median per unit relative deviation (template T3 + eps X): " + ";  ".join(out))
