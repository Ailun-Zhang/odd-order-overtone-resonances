'S3m: pattern-free split of the joint drive column into its h22 and h32 parts (direct Kerr coupling, mixed).'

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

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
from common import W, OMEGA_C, CHI, CALIBRATION_DATA, Whitener, drive_from_z, exp_col  # noqa: E402
from mixing import mixing  # noqa: E402

variant = "Lev6_R0267_SR"
# Optional complex inputs are Z22 and pQ3 = Z32/Z22 at the remnant spin.
ZD = complex(*map(float, sys.argv[1].split(","))) if len(sys.argv) > 1 else 0.3983270 + 0.0899917j
PQ_D = complex(*map(float, sys.argv[2].split(","))) if len(sys.argv) > 2 else 0.11221 - 0.06998j
PQ_KY = 0.21551 - 0.01284j
Kp = drive_from_z(ZD)["K"]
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
    return tau, J, np.column_stack(cols), J(h22(t), h32(t))


def fit(B, extra, y):
    X = np.column_stack([B] + extra)
    sc = np.linalg.norm(X, axis=0)
    c, *_ = np.linalg.lstsq(X / sc, y, rcond=None)
    c = c / sc
    return c[B.shape[1]:], np.linalg.norm(y - X @ c)


fmt = lambda z: f"{abs(z):5.2f}@{np.degrees(np.angle(z)):+5.0f}"
print(f"K_pred (direct Z22) = {Kp:.5f}; mu3_221 = {mu1:.5f}; pQ3 direct {PQ_D}, KY {PQ_KY}")
print("columns: a_S, a_X free; K_22 = a_S, K_32 = a_X D/(mu1 - pQ3_direct), both / K_pred at +3 M_i; pq_eff = mu1 - a_X D/a_S")
trials = [("Omega", OMEGA_C), ("Re0.50", complex(0.50, OMEGA_C.imag)), ("Re0.555", complex(0.555, OMEGA_C.imag)),
          ("Re0.58", complex(0.58, OMEGA_C.imag)), ("g0.20", complex(OMEGA_C.real, -0.20)),
          ("g0.29", complex(OMEGA_C.real, -0.29))]
for t0 in (3, 4, 6, 8):
    for n32 in (5, 6):
        tau, J, B, y = setup(t0, n32)
        r0 = np.linalg.norm(y - B @ np.linalg.lstsq(B, y, rcond=None)[0])
        print(f"\n t0={t0} n32={n32}: drive-free residual {r0:.4e}")
        for name, w in trials:
            u1, v = exp_col(W[1], tau), exp_col(w, tau)
            D = 1j * (w - W[1])
            S = J((u1 - v) / D, mu1 * (u1 - v) / D)
            Xc = J(0 * v, v)
            tr = np.exp(1j * w * (t0 - 3) / 0.952)          # transport t0 -> +3 M_i (as s3l)
            (aS,), rS = fit(B, [S], y)
            (aX,), rX = fit(B, [Xc], y)
            (aS2, aX2), rSX = fit(B, [S, Xc], y)
            _, rD = fit(B, [S + ((mu1 - PQ_D) / D) * Xc], y)
            _, rK = fit(B, [S + ((mu1 - PQ_KY) / D) * Xc], y)
            K22, K32 = aS2 * tr / Kp, aX2 * D / (mu1 - PQ_D) * tr / Kp
            pq_eff = mu1 - aX2 * D / aS2
            dr = lambda r: 100 * (1 - r / r0)
            print(f"   {name:7s} drop S {dr(rS):5.1f}% | X {dr(rX):5.1f}% | S+X {dr(rSX):5.1f}% | joint direct {dr(rD):5.1f}%"
                  f" | joint KY {dr(rK):5.1f}% || K_22/Kp {fmt(K22)}  K_32/Kp {fmt(K32)}  pq_eff {pq_eff.real:+.3f}"
                  f"{pq_eff.imag:+.3f}i")
