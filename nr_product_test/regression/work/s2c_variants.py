"""S2c: numerical-noise amplification of candidate cubic estimators, from the stored variants (lower resolution, second
worldtube radius): 100 |Z(variant) - Z(primary)| / |Z(primary)| per start time.  Only DIFFERENCES between variants are
printed (no comparison with theory; used to choose the estimator).  Each variant is analysed with its own parents.
Usage: python -B s2c_variants.py <sim> [...]
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403

CONF = [("base", 3, "th"), ("ad+bc+aab+ot3", 3, "ot"), ("ad+bc+aab+ot3", 4, "ot"), ("ad+bc+aab+ot3", 5, "ot"), ("ad+bc+aab+ot3+l860", 4, "ot"),
        ("ad+bc+aab+ot3+l860", 5, "ot"), ("ad+aab+ot3", 4, "ot"), ("ad+aab+ot3", 5, "ot"), ("ad+ot3", 4, "ot"), ("ad+ot3", 5, "ot"), ("ad+bc+ot3", 5, "ot")]
T0 = list(range(6, 27, 2))
for name in sys.argv[1:]:
    S = Sim(name); P = Parents(S); V = [Sim(name, variant=i) for i in (0, 1)]; PV = [Parents(v) for v in V]
    print(f"== {name}: 100 |dZ|/|Z| (lower resolution / second radius) at t0 = " + " ".join(f"{x:>9d}" for x in T0))
    for (model, N6, r44) in CONF:
        row = []
        for t0 in T0:
            z = fit66(S, P, t0, N6, model, r44=r44)[0][-1]
            d = [abs(fit66(v, pv, t0, N6, model, r44=r44)[0][-1] - z) / abs(z) * 100 for v, pv in zip(V, PV)]
            row.append(f"{d[0]:4.2f}/{d[1]:4.2f}")
        print(f"   {model:20s} N6={N6}:                                       " + " ".join(f"{x:>9s}" for x in row))
