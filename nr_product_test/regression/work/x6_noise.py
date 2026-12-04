"""X6: how different is extrapolated strain from CCE strain of the same simulation (ExtCCE 0001 Lev5) in the fit window?
rms over t in [8, 70] M of (extrapolated, late-strain superrest) - (CCE superrest), after a common time shift and azimuthal
rotation fitted on h22; also N3 against N4.  Usage: python -B x6_noise.py"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from x3_lib import *  # noqa: F401,F403
from scipy.optimize import least_squares
from scipy.interpolate import CubicSpline
C = Sim("0001"); z4 = np.load(XD / "extcce0001_Lev5_N4_extrap_SR.npz"); z3 = np.load(XD / "extcce0001_Lev5_N3_extrap_SR.npz"); zr = np.load(XD / "extcce0001_Lev5_N4_extrap.npz")
def cmp(lab, ta, Ma, tb, Mb):
    m = (tb >= 8) & (tb <= 70); spl = CubicSpline(ta, Ma, axis=0)
    def res(p):
        d = spl(tb[m] + p[0])[:, 8] * np.exp(2j * p[1]) - Mb[m, 8]; return np.concatenate([d.real, d.imag]) * 1e3
    p = least_squares(res, [0.0, 0.0], x_scale=[0.01, 0.01]).x; A = spl(tb[m] + p[0]); out = []
    for (l, mm) in ((2, 2), (4, 4), (6, 6), (5, 4), (7, 6)):
        d = A[:, l * (l + 1) + mm] * np.exp(1j * mm * p[1]) - Mb[m, l * (l + 1) + mm]
        out.append(f"({l},{mm}) {np.sqrt(np.mean(abs(d)**2)):.1e} [{np.sqrt(np.mean(abs(d)**2))/np.sqrt(np.mean(abs(Mb[m, l*(l+1)+mm])**2)):.1e}]")
    print(f"{lab}: dt {p[0]:+.4f} M, dphi {p[1]:+.5f}; rms difference [relative]: " + "  ".join(out))
cmp("extrap N4 superrest - CCE superrest", z4["t"], z4["modes"], C.t, C.modes)
cmp("extrap N4 raw       - CCE superrest", zr["t"], zr["modes"], C.t, C.modes)
cmp("extrap N3 superrest - extrap N4 superrest", z3["t"], z3["modes"], z4["t"], z4["modes"])
V = Sim("0001", variant=1); cmp("CCE second radius   - CCE primary     ", V.t, V.modes, C.t, C.modes)
