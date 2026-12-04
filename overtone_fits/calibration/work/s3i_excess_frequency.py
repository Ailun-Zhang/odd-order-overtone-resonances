"""S3i: the frequency of the h32 excess (prediction-independent test of the cubic tone).

Joint h22 + h32 model with fixed Kerr angular patterns (as s3f) plus ONE extra h32-only damped sinusoid
X exp(-i w_X tau) with free complex amplitude and free complex frequency (variable projection over w_X).
Hypotheses: cubic tone I0^2 conj(I0) -> w_X = Omega = 2 w0 - conj(w0) = 0.52912-0.24326i;
221 angular-pattern mismatch -> w_X = w221 = 0.51745-0.24517i; (3,2,n) mis-modelling -> Re w_X ~ 0.66-0.76;
(2,2,n>=2) leakage error -> Im w_X <= -0.41. |Omega - w221| = 0.01183.
Usage: python s3i_excess_frequency.py [variant] [detector]
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from common import W, OMEGA_C, CHI, CALIBRATION_DATA, Whitener, exp_col
from mixing import mixing

WORK = Path(__file__).resolve().parent
variant = sys.argv[1] if len(sys.argv) > 1 else "Lev6_R0267_SR"
DET = sys.argv[2] if len(sys.argv) > 2 else "LISA"
an = np.load(CALIBRATION_DATA / f"analysis_0305_{variant}.npz")
raw = np.load(CALIBRATION_DATA / "waveforms" / f"0305_{variant}.npz")
shift, rot = float(an["corrected_peak_minus_native_M"]), complex(an["phase_to_ky"])
h22 = CubicSpline(raw["t"], raw["h22"] * rot)
h32 = CubicSpline(raw["t"], raw["h32"] * rot)
aux = list(csv.DictReader(open(WORK / "qnm_aux.csv", encoding="utf-8")))
M32 = [complex(float(r["w_h_re"]), float(r["w_h_im"])) for r in aux if int(r["ell"]) == 3]
M32 = sorted(M32, key=lambda w: -w.imag)
P22 = [mixing(2, 2, CHI * W[n])[3] for n in range(8)]
P32 = [mixing(3, 2, CHI * w)[2] for w in M32]


def fit(t0, N, n32, w_start):
    wh = Whitener(DET, t0=float(t0))
    tau, t = wh.tau, wh.t + shift
    J = lambda a, b: np.concatenate([wh(a), wh(b)])
    base = [J(exp_col(W[n], tau), P22[n] * exp_col(W[n], tau)) for n in range(N + 1)]
    base += [J(P32[k] * exp_col(M32[k], tau), exp_col(M32[k], tau)) for k in range(n32)]
    one = np.ones_like(tau, dtype=complex)
    base += [J(one, 0 * one), J(0 * one, one)]
    B = np.column_stack(base)
    y = J(h22(t), h32(t))
    zero = np.zeros_like(tau, dtype=complex)

    def solve(wx):
        X = np.column_stack([B, J(zero, exp_col(wx, tau))])
        a, *_ = np.linalg.lstsq(X, y, rcond=None)
        return a, y - X @ a

    def resid(p):
        r = solve(complex(p[0], p[1]))[1]
        return np.concatenate([r.real, r.imag])

    s = least_squares(resid, [w_start.real, w_start.imag], x_scale=[1e-2, 1e-2], xtol=1e-12, ftol=1e-14,
                      gtol=1e-14)
    wx = complex(*s.x)
    a, r = solve(wx)
    a0, *_ = np.linalg.lstsq(B, y, rcond=None)
    r0 = y - B @ a0
    X3 = a[-1] * np.exp(1j * wx * (t0 - 3) / 0.952)          # amplitude transported back to +3 M_i
    # local curvature -> rough statistical scale is irrelevant here (noiseless); report the objective drop
    return wx, X3, np.linalg.norm(r) / np.linalg.norm(r0)


print(f"variant {variant}, detector weighting {DET}; Omega = {OMEGA_C:.5f}, w221 = {W[1]:.5f}")
print(" t0 N n32 | w_X                 (w_X-Omega)/|D|      (w_X-w221)/|D|  | X(+3M)            |X|     resid ratio")
rows = []
Dabs = abs(OMEGA_C - W[1])
for t0 in (3, 4, 6, 8):
    for n32 in (3, 4, 5, 6):
        for start in (OMEGA_C, W[1]):
            wx, X3, rr = fit(t0, 5, n32, start)
            a, b = (wx - OMEGA_C) / Dabs, (wx - W[1]) / Dabs
            rows.append((variant, t0, 5, n32, start.real, wx.real, wx.imag, X3.real, X3.imag, rr))
            print(f" {t0:2d} 5 {n32}  | {wx.real:.5f}{wx.imag:+.5f}i  {a.real:+6.2f}{a.imag:+6.2f}i  {b.real:+6.2f}"
                  f"{b.imag:+6.2f}i | {X3.real:+.5f}{X3.imag:+.5f}i {abs(X3):.4f}  {rr:.3f}"
                  + ("  (start w221)" if start == W[1] else ""))
with open(WORK / f"s3i_excess_frequency_{variant}_{DET}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["variant", "t0", "N", "n32", "start_re", "wX_re", "wX_im", "X3_re", "X3_im", "resid_ratio"])
    w.writerows(rows)
