'Quadratic (4,4) control.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403

sims = sys.argv[1:] or ORDER
T0 = list(range(4, 29, 2)); SHOW = (4, 6, 8, 12, 16, 20, 24)
summary = {}
for name in sims:
    S = Sim(name); P = Parents(S)
    print(f"== {name} chi_f {S.chi:.4f}: R00 {fmt5(P.R00)}  eps01 {P.eps01.real:+.4f}{P.eps01.imag:+.4f}i  eps11 {P.eps11.real:+.4f}{P.eps11.imag:+.4f}i"
          f"  A0 {fmt(P.A[0])} A1 {fmt(P.A[1])} A2 {fmt(P.A[2])}  B0 {fmt(P.B[0])} B1 {fmt(P.B[1])}  D0 {abs(P.D[0]):.2e} D1 {abs(P.D[1]):.2e}")
    for model in ("base", "ot", "ab", "ab+ot"):
        for N4 in (3, 4, 5):
            r = {t0: fit44(S, P, t0, N4, model)[0][-1] / P.R00 for t0 in T0}
            v = np.array([r[t0] for t0 in T0 if 8 <= t0 <= 24])
            summary[(name, model, N4)] = (v.mean(), np.std(abs(v)), np.std(np.degrees(np.angle(v))))
            print(f"   {model:6s} N4={N4}: " + " ".join(f"{t0}:{abs(r[t0]):.3f},{np.degrees(np.angle(r[t0])):+4.1f}" for t0 in SHOW)
                  + f"  | t0 8-24: {abs(v.mean()):.4f} +- {np.std(abs(v)):.4f}, {np.degrees(np.angle(v.mean())):+.2f} +- {np.std(np.degrees(np.angle(v))):.2f} deg")
print("\nSUMMARY  mean R/R00 over t0 = 8..24 (modulus +- scatter, phase deg) per model, N4 = 3 | 4 | 5")
for name in sims:
    for model in ("base", "ot", "ab", "ab+ot"):
        print(f"  {name} {model:6s} " + " | ".join(f"{abs(summary[(name, model, N)][0]):.4f}+-{summary[(name, model, N)][1]:.4f},{np.degrees(np.angle(summary[(name, model, N)][0])):+5.2f}" for N in (3, 4, 5)))
