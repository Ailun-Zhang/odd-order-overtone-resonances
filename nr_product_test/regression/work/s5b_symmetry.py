'S5b (Q4): reflection symmetry of the NR modes (the theory parent is the nonprecessing combination, h_{l,-m} = (-1)^l conj(h_lm)),\nand the sign/conjugation convention through the second-order control (R44 real part positive, phase equal to theory).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from reg import *  # noqa: F401,F403
for name in ORDER:
    S = Sim(name); m = (S.t >= 0) & (S.t <= 60); out = []
    for (l, mm) in ((2, 2), (3, 2), (4, 4), (6, 6)):
        a, b = S.h(l, mm)[m], S.h(l, -mm)[m]
        out.append(f"({l},{mm}): {np.max(abs(b - (-1) ** l * np.conj(a))) / np.max(abs(a)):.1e}")
    P = Parents(S); r = np.mean([fit44(S, P, t0, 5, "ab+ot")[0][-1] for t0 in range(8, 25, 2)])
    print(f"{name}: max |h_(l,-m) - (-1)^l conj(h_lm)| / max |h_lm| on [0, 60]: " + "  ".join(out) + f"   R44 NR {fmt5(r)}  theory {fmt5(P.R00)}")
