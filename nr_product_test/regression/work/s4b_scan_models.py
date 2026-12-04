"""Start-time dependence of the six-fit control for Z66 divided by its Kerr value.
Models: ot3 (no extra parent), ad+ot3, ad+aab+ot3, aab+ot3; N6 = 3, 4, 5; t0 = 6..26.
Usage: python -B s4b_scan_models.py <sim> [...]
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403
T0 = list(range(6, 27, 2))
for name in sys.argv[1:]:
    S = Sim(name); P = Parents(S); zt = z66_theory(S.chi)
    print(f"== {name} chi_f {S.chi:.4f}: Z66/theory (modulus, dphase deg) at t0 = " + " ".join(f"{x:>10d}" for x in T0))
    for model in ("ot3", "ad+ot3", "ad+aab+ot3", "aab+ot3"):
        for N6 in (3, 4, 5):
            r = [fit66(S, P, t0, N6, model)[0][-1] / zt for t0 in T0]
            print(f"   {model:11s} N6={N6}:                               " + " ".join(f"{abs(x):.3f},{np.degrees(np.angle(x)):+5.1f}" for x in r))
