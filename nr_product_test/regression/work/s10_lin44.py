"""Test the linear overtones (5,4,n<=M4) in the h44 regression, with and without the Kerr couplings for the (3,2) products."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403
from s9_diff44 import RABT, R0212  # noqa: E402  (tables only; guarded below)
ang = lambda z: np.degrees(np.angle(z)); T44 = list(range(8, 25, 2))
for name in sys.argv[1:]:
    S = Sim(name); P = Parents(S); U0 = Pure(S, P); e = S.e; A = P.A; a = U0.a
    key = min(RABT, key=lambda c: abs(c - S.chi)); RAB = RABT[key]
    b0 = P.B[0] * e((3, 2, 0)); b1 = P.B[1] * e((3, 2, 1)); a1 = A[1] * e((2, 2, 1))
    prod = RAB[(0, 0)] * (a - a1) * b0 + RAB[(1, 0)] * a1 * b0 + RAB[(0, 1)] * (a - a1) * b1 + RAB[(1, 1)] * a1 * b1
    T2 = a ** 2 + P.eps01 * P.E01 + P.eps11 * P.E11
    if key in R0212:
        T2 = T2 + (R0212[key][0] / (2 * P.R00) - 1) * 2 * A[0] * A[2] * e((2, 2, 0)) * e((2, 2, 2)) + (R0212[key][1] / (2 * P.R00) - 1) * 2 * A[1] * A[2] * e((2, 2, 1)) * e((2, 2, 2))
    print(f"== {name} chi_f {S.chi:.4f}")
    for lab, yy in (("with same_sign (3,2) products", S.h(4, 4) - prod), ("without (3,2) products ", S.h(4, 4))):
        for M4 in (0, 1, 2):
            lin = [e((4, 4, n)) for n in range(6)] + [e((5, 4, n)) for n in range(M4 + 1)]
            r, amp, rms12 = [], [], None
            for t0 in T44:
                c, rms = lsq(yy, S.mask(t0), lin + [T2]); r.append(c[-1] / P.R00); amp.append(c[7] if M4 >= 1 else 0)
                rms12 = rms if t0 == 12 else rms12
            r = np.array(r); amp = np.array(amp)
            print(f"   {lab} M4={M4}: mean {abs(r.mean()):.4f} +- {np.std(abs(r)):.4f}, {ang(r.mean()):+.2f} deg; rms(12) {rms12:.1e}; values " + " ".join(f"{abs(x):.3f}" for x in r)
                  + (f"; (5,4,1) copy {abs(amp.mean()):.1e}@{ang(amp.mean()):+.0f} (scatter {100*np.sqrt(np.mean(abs(amp-amp.mean())**2))/abs(amp.mean()):.0f}%)" if M4 >= 1 else ""))
