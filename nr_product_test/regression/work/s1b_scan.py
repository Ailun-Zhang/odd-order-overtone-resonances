'S1b: start-time scans of the unchanged common-coupling regressions, for orientation (no new estimator):\nR44(t0) for N4 = 2..5 and Z66(t0) = c + Q R44_theory for N6 = 2..5, t0 = 4..30 M_i, T = 70; ratio to theory and phase difference.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from common import *  # noqa: F401,F403

for name in sys.argv[1:]:
    S = Sim(name); rth = r44_kmy(S.chi); zt = z66_theory(S.chi)
    h22, h44, h66, h33 = S.h(2, 2), S.h(4, 4), S.h(6, 6), S.h(3, 3)
    t0s = list(range(4, 31, 2))
    print(f"== {name} chi_f {S.chi:.4f}: R44 theory {fmt5(rth)}, Z66 theory {fmt5(zt)};  |h22| at t0: " + " ".join(f"{abs(h22[np.argmin(abs(S.t - x))]):.3f}" for x in t0s))
    print("   R44/theory (modulus, dphase deg) by N4; t0 = " + " ".join(f"{x:>11d}" for x in t0s))
    for N4 in (2, 3, 4, 5):
        row = []
        for t0 in t0s:
            c, rms = lsq(h44, S.mask(t0), [S.e((4, 4, n)) for n in range(N4 + 1)] + [S.e((5, 4, 0)), h22 ** 2])
            row.append(f"{abs(c[-1])/abs(rth):.3f},{np.degrees(np.angle(c[-1]/rth)):+5.1f}")
        print(f"   N4={N4}:                                    " + " ".join(f"{x:>11s}" for x in row))
    print("   Z66/theory with theory R44 (modulus, dphase deg) by N6; then rms")
    for N6 in (2, 3, 4, 5):
        row, rr = [], []
        for t0 in t0s:
            quad = h22 * (h44 - rth * h22 ** 2) + (RHO33 * h33 ** 2 if S.odd else 0)
            c, rms = lsq(h66, S.mask(t0), [S.e((6, 6, n)) for n in range(N6 + 1)] + [S.e((7, 6, 0)), S.one, quad, h22 ** 3])
            row.append(f"{abs(c[-1])/abs(zt):.3f},{np.degrees(np.angle(c[-1]/zt)):+5.1f}"); rr.append(f"{rms:.1e}")
        print(f"   N6={N6}:                                    " + " ".join(f"{x:>11s}" for x in row))
        print(f"        rms:                                 " + " ".join(f"{x:>11s}" for x in rr))
