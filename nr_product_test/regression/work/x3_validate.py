"""Compare CCE strain in the remnant superrest frame with extrapolated center-of-mass strain including memory, before the remnant-frame transformation.
Usage: python -B x3_validate.py
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from x3_lib import *  # noqa: F401,F403
reg_sim("E0001_N4", "ExtCCE 0001 extrapolated N4", "extcce0001_Lev5_N4_extrap.npz", ["extcce0001_Lev5_N3_extrap.npz"], 10)
reg_sim("X2420", "SXS:BBH:2420 N2", "sxs2420_Lev3_N2.npz", [], 10)
reg_sim("X2509", "SXS:BBH:2509 N2", "sxs2509_Lev3_N2.npz", [], 14)
for tag, w0 in (("0001", 10), ("E0001_N4", 10), ("0002", 10), ("X2420", 10), ("0004", 14), ("X2509", 14)):
    print(line(tag, w0, variants=tag.startswith("E"))[0])
