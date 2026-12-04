"""X5: data-type validation after the strain-only superrest fix (X4).  Usage: python -B x5_validate_sr.py"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from x3_lib import *  # noqa: F401,F403
reg_sim("E0001_N4_SR", "ExtCCE 0001 extrapolated N4, late-strain superrest", "extcce0001_Lev5_N4_extrap_SR.npz", ["extcce0001_Lev5_N3_extrap_SR.npz"], 10)
reg_sim("X2420_SR", "SXS:BBH:2420 N2, late-strain superrest", "sxs2420_Lev3_N2_SR.npz", [], 10)
reg_sim("X2509_SR", "SXS:BBH:2509 N2, late-strain superrest", "sxs2509_Lev3_N2_SR.npz", [], 14)
for tag, w0 in (("E0001_N4_SR", 10), ("X2420_SR", 10), ("X2509_SR", 14)):
    print(line(tag, w0)[0])
