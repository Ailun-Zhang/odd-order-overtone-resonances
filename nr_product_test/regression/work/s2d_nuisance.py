"""S2d: sizes of the nuisance couplings in the real data (for realistic injections; the cubic coefficient is NOT printed):
extended model  h66 = lin + Q h22 c + P1 h22 d + P2 b c + P3 h22^2 b + Z (h22^3 [+ overtone correction])
couplings per unit parents: Q (2,2)x(4,4), P1 = Q_ad (2,2)x(5,4), P2 = Q_bc (3,2)x(4,4), P3 = Z_aab (2,2)^2 (3,2).
Usage: python -B s2d_nuisance.py <sim> [...]
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403
f3 = lambda x: f"{abs(x):.3f}@{np.degrees(np.angle(x)):+4.0f}"
for name in sys.argv[1:]:
    S = Sim(name); P = Parents(S)
    print(f"== {name} chi_f {S.chi:.4f}   t0: Q | Q_ad | Q_bc | Z_aab | rms      (model ad+bc+aab+ot3)")
    for N6 in (3, 4, 5):
        for t0 in (4, 6, 8, 10, 12, 14):
            c, rms = fit66(S, P, t0, N6, "ad+bc+aab+ot3")
            n = N6 + 3
            print(f"   N6={N6} t0={t0:2d}: Q {f3(c[n])} | Q_ad {f3(c[n+1])} | Q_bc {f3(c[n+2])} | Z_aab {f3(c[n+3])} | rms {rms:.1e}")
    print("   single extra column (model ad+ot3), N6 = 4: " + "  ".join(f"t0={t0}: Q_ad {f3(fit66(S, P, t0, 4, 'ad+ot3')[0][7])}" for t0 in (6, 8, 10, 12, 14, 16, 18)))
