"""Test the (3,2) strain residual with the direct Kerr angular ratio Z32/Z22."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
from common import W, OMEGA_C, CHI, CALIBRATION_DATA, Whitener, drive_from_z, exp_col  # noqa: E402
from mixing import mixing  # noqa: E402

variant = "Lev6_R0267_SR"
# Optional complex inputs are Z22 and pQ3 = Z32/Z22 at the remnant spin.
ZD = complex(*map(float, sys.argv[1].split(","))) if len(sys.argv) > 1 else 0.3983270 + 0.0899917j
PQ_D = complex(*map(float, sys.argv[2].split(","))) if len(sys.argv) > 2 else 0.11221 - 0.06998j
PQ_KY = 0.21551 - 0.01284j
o = drive_from_z(ZD)
an = np.load(CALIBRATION_DATA / f"analysis_0305_{variant}.npz")
raw = np.load(CALIBRATION_DATA / "waveforms" / f"0305_{variant}.npz")
shift, rot = float(an["corrected_peak_minus_native_M"]), complex(an["phase_to_ky"])
h22 = CubicSpline(raw["t"], raw["h22"] * rot)
h32 = CubicSpline(raw["t"], raw["h32"] * rot)
aux = list(csv.DictReader(open(WORK / "qnm_aux.csv", encoding="utf-8")))
M32 = sorted([complex(float(r["w_h_re"]), float(r["w_h_im"])) for r in aux if int(r["ell"]) == 3], key=lambda w: -w.imag)
P22 = [mixing(2, 2, CHI * W[n])[3] for n in range(8)]
P32 = [mixing(3, 2, CHI * w)[2] for w in M32]
mu1 = P22[1]


def setup(t0, n32, N=5):
    wh = Whitener("LISA", t0=float(t0))
    tau, t = wh.tau, wh.t + shift
    J = lambda a, b: np.concatenate([wh(a), wh(b)])
    cols = [J(exp_col(W[n], tau), P22[n] * exp_col(W[n], tau)) for n in range(N + 1)]
    cols += [J(P32[k] * exp_col(M32[k], tau), exp_col(M32[k], tau)) for k in range(n32)]
    one = np.ones_like(tau, dtype=complex)
    cols += [J(one, 0 * one), J(0 * one, one)]
    return wh, tau, J, np.column_stack(cols), J(h22(t), h32(t))


def drive_col(J, tau, w, pq):
    u1, v = exp_col(W[1], tau), exp_col(w, tau)
    D = 1j * (w - W[1])
    return J((u1 - v) / D, (mu1 * u1 - pq * v) / D)


def solve(B, col, y):
    X = np.column_stack([B, col])
    sc = np.linalg.norm(X, axis=0)
    c, *_ = np.linalg.lstsq(X / sc, y, rcond=None)
    c = c / sc
    return c[-1], np.linalg.norm(y - X @ c)


trials = [("Omega", OMEGA_C)]
trials += [(f"Re{x:.2f}", complex(x, OMEGA_C.imag)) for x in (0.40, 0.44, 0.48, 0.50, 0.555, 0.58, 0.62, 0.66)]
trials += [(f"g{g:.2f}", complex(OMEGA_C.real, -g)) for g in (0.16, 0.20, 0.29, 0.33)]
Kp = abs(o["K"])
print(f"direct Z22 {ZD}, pQ3 {PQ_D}; predicted |K| = {Kp:.3e}; |pQ3 - mu3_221|: direct {abs(PQ_D-mu1):.4f}, KY {abs(PQ_KY-mu1):.4f}")
for t0, n32 in [(3, 5), (3, 6), (6, 5), (8, 5)]:
    wh, tau, J, B, y = setup(t0, n32)
    r0 = np.linalg.norm(y - B @ np.linalg.lstsq(B, y, rcond=None)[0])
    print(f"\n t0={t0} n32={n32}: drive-free residual norm {r0:.4e}")
    for name, w in trials:
        drops = []
        for pq in (PQ_D, PQ_KY, mu1):
            k, r = solve(B, drive_col(J, tau, w, pq), y)
            drops.append((100 * (1 - r / r0), abs(k * np.exp(1j * w * (t0 - 3) / 0.952)) / Kp))
        print(f"   {name:7s} w={w.real:.3f}{w.imag:+.3f}i: residual drop / |K-hat(+3M)|/|K_pred|: direct pattern "
              f"{drops[0][0]:5.2f}% {drops[0][1]:6.2f} | KY pattern {drops[1][0]:5.2f}% {drops[1][1]:6.2f} | "
              f"no angular excess (h22 secular only) {drops[2][0]:5.2f}%")
    kD, _ = solve(B, drive_col(J, tau, OMEGA_C, PQ_D), y)
    kK, _ = solve(B, drive_col(J, tau, OMEGA_C, PQ_KY), y)
    print(f"   (c) K-hat at Omega: direct pattern {abs(kD):.3e}@{np.degrees(np.angle(kD)):+.0f}, KY pattern {abs(kK):.3e}@"
          f"{np.degrees(np.angle(kK)):+.0f}; ratio {abs(kD)/abs(kK):.2f} vs |pQ_KY-mu|/|pQ_D-mu| = {abs(PQ_KY-mu1)/abs(PQ_D-mu1):.2f}")

    def res(p):
        X = np.column_stack([B, drive_col(J, tau, complex(p[0], p[1]), PQ_D)])
        c, *_ = np.linalg.lstsq(X, y, rcond=None)
        rr = y - X @ c
        return np.concatenate([rr.real, rr.imag])

    for st in (OMEGA_C, W[1] + 0.004 - 0.002j):
        s = least_squares(res, [st.real, st.imag], x_scale=[1e-2, 1e-2], xtol=1e-12, ftol=1e-14, gtol=1e-14)
        print(f"   (b) free frequency of the joint drive column from {st:.4f}: w = {s.x[0]:.5f}{s.x[1]:+.5f}i "
              f"(Omega {OMEGA_C:.5f})")
