"""S3c: nonlinear free-omega_221 fits of the noiseless NR waveform vs the linear projection (LISA weighting).

For fit models {u_0..u_N} with omega_221 free (complex, amplitudes profiled), compare the fitted shift
omega_221(fit) - omega_221(Kerr) for (i) the NR waveform (CCE superrest), (ii) NR + the predicted drive C v (z_ratio)
added on top (the paired difference isolates the drive), with the linear-projection estimates i c / B_fit.
Also reports the fractional frequency and damping shifts.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import least_squares
from common import W, OMEGA_C, Z_CASES, Whitener, drive_from_z, exp_col, nr_cce

det = sys.argv[1] if len(sys.argv) > 1 else "LISA"
z = Z_CASES["ratio"]
o = drive_from_z(z)
cce, _ = nr_cce()


def fit_free(wh, y, N):
    fixed = [wh(exp_col(W[n], wh.tau)) for n in range(N + 1) if n != 1]

    def resid(p):
        w1 = complex(p[0], p[1])
        X = np.column_stack([wh(exp_col(w1, wh.tau))] + fixed)
        a, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ a
        return np.concatenate([r.real, r.imag])

    sol = least_squares(resid, [W[1].real, W[1].imag], x_scale=[0.01, 0.01], xtol=1e-12, ftol=1e-14, gtol=1e-14)
    w1 = complex(*sol.x)
    X = np.column_stack([wh(exp_col(w1, wh.tau))] + fixed)
    a, *_ = np.linalg.lstsq(X, y, rcond=None)
    return w1, a[0]


def linear_shift(wh, y, N):
    X = np.column_stack([wh(exp_col(W[n], wh.tau)) for n in range(N + 1)] + [wh(wh.tau * exp_col(W[1], wh.tau))])
    a, *_ = np.linalg.lstsq(X, y, rcond=None)
    return 1j * a[-1] / a[1]


print(f"{det}: Kerr w221 = {W[1]:.6f}; predicted local drive shift iK/B_d = {o['shift']:.6f}")
print(" t0 N | NR: dw nonlinear (dfreq%, dgamma%) | linear proj | NR+drive minus NR (nonlinear) | drive linear proj")
for t0, N in [(3, 1), (6, 1), (10, 1), (3, 3), (3, 4), (4, 4), (6, 3)]:
    wh = Whitener(det, t0=float(t0))
    tau3 = wh.tau_from(3.0)
    y = wh(cce(wh.t))
    yd = wh(o["C"] * exp_col(OMEGA_C, tau3))
    w_nr, a_nr = fit_free(wh, y, N)
    w_on, _ = fit_free(wh, y + yd, N)
    dw = w_nr - W[1]
    ddrive = w_on - w_nr
    lin_nr = linear_shift(wh, y, N)
    lin_d = linear_shift(wh, y + yd, N) - lin_nr
    print(f"{t0:3d} {N} | {dw.real:+.5f}{dw.imag:+.5f}i ({100*dw.real/W[1].real:+6.2f}%, {100*dw.imag/W[1].imag:+6.2f}%)"
          f" | {lin_nr.real:+.5f}{lin_nr.imag:+.5f}i | {ddrive.real:+.6f}{ddrive.imag:+.6f}i "
          f"({100*ddrive.real/W[1].real:+.3f}%, {100*ddrive.imag/W[1].imag:+.3f}%) | {lin_d.real:+.6f}{lin_d.imag:+.6f}i"
          f" | |dw_NR/dw_drive| = {abs(dw/ddrive):.1f}")
