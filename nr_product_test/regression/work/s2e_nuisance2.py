"""S2e: nuisance couplings in reduced extended models (the cubic coefficient is NOT printed).
  'ad'      one product column h22 d(t)                 -> Q_ad (absorbs (3,2)x(4,4) as well: nearly the same frequency)
  'ad+aab'  plus the cubic column h22^2 b(t)            -> Q_ad, Z_aab
  'aab'     only the cubic column
Usage: python -B s2e_nuisance2.py <sim> [...]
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
T0 = (6, 8, 10, 12, 14, 16, 18, 20)
for name in sys.argv[1:]:
    S = Sim(name); P = Parents(S)
    print(f"== {name} chi_f {S.chi:.4f}  t0 = " + " ".join(f"{x:>10d}" for x in T0))
    for N6 in (3, 4, 5):
        n = N6 + 3
        print(f"   N6={N6} ad:      Q_ad  " + " ".join(f"{f3(fit66(S, P, t0, N6, 'ad+ot3')[0][n+1]):>10s}" for t0 in T0))
        r = [fit66(S, P, t0, N6, 'ad+aab+ot3')[0] for t0 in T0]
        print(f"   N6={N6} ad+aab:  Q_ad  " + " ".join(f"{f3(c[n+1]):>10s}" for c in r))
        print(f"   N6={N6} ad+aab:  Z_aab " + " ".join(f"{f3(c[n+2]):>10s}" for c in r))
        print(f"   N6={N6} aab:     Z_aab " + " ".join(f"{f3(fit66(S, P, t0, N6, 'aab+ot3')[0][n+1]):>10s}" for t0 in T0))
        print(f"   N6={N6} rms base/ad/ad+aab: " + " ".join(f"{fit66(S, P, t0, N6, 'ot3')[1]:.1e}/{fit66(S, P, t0, N6, 'ad+ot3')[1]:.1e}/{fit66(S, P, t0, N6, 'ad+aab+ot3')[1]:.1e}" for t0 in (8, 12, 16)))
