"""Fit the second-order difference tone (6,6,0) x conj(2,2,0) -> (4,4).
Model D44: h44 - theory (2,2,n)x(3,2,n') products = (4,4,n<=N4) + (5,4,0) + R44 T2 + P_d e660 conj(h22).
Prints mean, scatter of R44/R44_00 over t0 = 8..24, the coefficient P_d, rms at t0 = 12, and placebo columns
(e^{-i (w660 + dw) tau} conj(h22), dw = -0.10, +0.10, +0.20).  Usage: python -B s9_diff44.py <sim> [...]"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403
RABT = {0.6864: {(0, 0): -0.0797974 - 0.0034981j, (1, 0): -0.0556538 + 0.0113493j, (0, 1): -0.0954305 + 0.0147196j, (1, 1): -0.0682128 + 0.0254550j},
        0.8578: {(0, 0): -0.1069702 + 0.0106971j, (1, 0): -0.0864229 + 0.0215308j, (0, 1): -0.1069702 + 0.0106971j, (1, 1): -0.0864229 + 0.0215308j}}
R0212 = {0.6864: (0.2533465 - 0.0163859j, 0.2820381 + 0.0073771j)}
ang = lambda z: np.degrees(np.angle(z)); T44 = list(range(8, 25, 2))
for name in (sys.argv[1:] if __name__ == "__main__" else []):
    S = Sim(name); P = Parents(S); U0 = Pure(S, P); e = S.e; A = P.A; a = U0.a; h22 = S.h(2, 2)
    key = min(RABT, key=lambda c: abs(c - S.chi)); RAB = RABT[key]
    b0 = P.B[0] * e((3, 2, 0)); b1 = P.B[1] * e((3, 2, 1)); a1 = A[1] * e((2, 2, 1))
    prod = RAB[(0, 0)] * (a - a1) * b0 + RAB[(1, 0)] * a1 * b0 + RAB[(0, 1)] * (a - a1) * b1 + RAB[(1, 1)] * a1 * b1
    T2 = a ** 2 + P.eps01 * P.E01 + P.eps11 * P.E11
    if key in R0212:
        T2 = T2 + (R0212[key][0] / (2 * P.R00) - 1) * 2 * A[0] * A[2] * e((2, 2, 0)) * e((2, 2, 2)) + (R0212[key][1] / (2 * P.R00) - 1) * 2 * A[1] * A[2] * e((2, 2, 1)) * e((2, 2, 2))
    y = S.h(4, 4) - prod; w6 = S.W[(6, 6, 0)]
    print(f"== {name} chi_f {S.chi:.4f} (theory (3,2) products at {key}); w660 - conj(w220) = {w6 - np.conj(S.W[(2, 2, 0)]):.4f}")
    for N4 in (5, 4):
        lin = [e((4, 4, n)) for n in range(N4 + 1)] + [e((5, 4, 0))]
        for lab, yy, extra in (("theory (3,2) products only   ", y, None), ("D44: + e660 conj(h22)        ", y, e(w6) * np.conj(h22)), ("no (3,2) theory, + e660 conj ", S.h(4, 4), e(w6) * np.conj(h22)),
                               ("placebo dw = -0.10           ", y, e(w6 - 0.10) * np.conj(h22)), ("placebo dw = +0.10           ", y, e(w6 + 0.10) * np.conj(h22)), ("placebo dw = +0.20           ", y, e(w6 + 0.20) * np.conj(h22))):
            r, pd, rms12 = [], [], None
            for t0 in T44:
                c, rms = lsq(yy, S.mask(t0), lin + ([extra] if extra is not None else []) + [T2]); r.append(c[-1] / P.R00)
                if extra is not None:
                    pd.append(c[-2])
                if t0 == 12:
                    rms12 = rms
            r = np.array(r); pd = np.array(pd)
            s = f"   N4={N4} {lab}: R44/R00 mean {abs(r.mean()):.4f} +- {np.std(abs(r)):.4f}, {ang(r.mean()):+.2f} deg; rms(12) {rms12:.1e}"
            if len(pd):
                s += f"; P_d {abs(pd.mean()):.2e}@{ang(pd.mean()):+.0f} (scatter {100*np.sqrt(np.mean(abs(pd-pd.mean())**2))/abs(pd.mean()):.0f}%)"
            print(s + ("   values: " + " ".join(f"{abs(x):.3f}" for x in r) if lab.startswith("D44") else ""))
