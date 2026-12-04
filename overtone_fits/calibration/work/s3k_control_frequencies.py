"""S3k: is Omega special? Residual drop when one h32-only tone is added to the joint (2,2)+(3,2) model, by frequency.

Time domain, uniform weights on [t0, 60] M_i (no detector weighting). Base: (2,2,n<=N) pattern (1, mu3), (3,2,n<n32)
pattern (mu2, 1), DC in both harmonics. For each trial frequency w (Omega, w221 and a grid of controls with the same
damping 0.243 and Re w from 0.40 to 0.66, plus damping variations at Re Omega), add X exp(-i w tau) to h32 only and
report the relative drop of the joint residual norm and |X| (transported to +3 M_i).
If the cubic tone stood out, Omega would give a markedly larger drop than its neighbours.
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
from common import W, OMEGA_C, CHI, CALIBRATION_DATA, exp_col
from mixing import mixing

WORK = Path(__file__).resolve().parent
variant = sys.argv[1] if len(sys.argv) > 1 else "Lev6_R0267_SR"
an = np.load(CALIBRATION_DATA / f"analysis_0305_{variant}.npz")
raw = np.load(CALIBRATION_DATA / "waveforms" / f"0305_{variant}.npz")
shift, rot = float(an["corrected_peak_minus_native_M"]), complex(an["phase_to_ky"])
h22 = CubicSpline(raw["t"], raw["h22"] * rot)
h32 = CubicSpline(raw["t"], raw["h32"] * rot)
aux = list(csv.DictReader(open(WORK / "qnm_aux.csv", encoding="utf-8")))
M32 = sorted([complex(float(r["w_h_re"]), float(r["w_h_im"])) for r in aux if int(r["ell"]) == 3], key=lambda w: -w.imag)
MIR = [complex(float(r["w_h_re"]), float(r["w_h_im"])) for r in aux if int(r["m"]) == -2]
P22 = [mixing(2, 2, CHI * W[n])[3] for n in range(8)]
P32 = [mixing(3, 2, CHI * w)[2] for w in M32]
MF = 0.952
trials = [("Omega", OMEGA_C), ("w221", W[1])]
trials += [(f"Re{x:.2f}", complex(x, OMEGA_C.imag)) for x in (0.40, 0.44, 0.48, 0.50, 0.555, 0.58, 0.62, 0.66)]
trials += [(f"g{g:.2f}", complex(OMEGA_C.real, -g)) for g in (0.16, 0.20, 0.29, 0.33)]
for t0, N, n32, nmir in [(3, 5, 6, 0), (3, 5, 6, 2), (6, 5, 6, 2), (8, 5, 5, 2)]:
    t = np.arange(t0, 60.0001, 0.1)
    tau = (t - t0) / MF
    one, zero = np.ones_like(tau, dtype=complex), np.zeros_like(tau, dtype=complex)
    c22 = [exp_col(W[n], tau) for n in range(N + 1)] + [P32[k] * exp_col(M32[k], tau) for k in range(n32)]
    c32 = [P22[n] * exp_col(W[n], tau) for n in range(N + 1)] + [exp_col(M32[k], tau) for k in range(n32)]
    c22 += [exp_col(MIR[k], tau) for k in range(nmir)] + [one, zero]
    c32 += [zero for k in range(nmir)] + [zero, one]
    B = np.vstack([np.column_stack(c22), np.column_stack(c32)])
    y = np.concatenate([h22(t + shift), h32(t + shift)])
    a0, *_ = np.linalg.lstsq(B, y, rcond=None)
    r0 = np.linalg.norm(y - B @ a0)
    print(f"\n t0={t0} N={N} n32={n32} mirror={nmir}: base residual rms {r0/np.sqrt(len(y)):.3e}")
    for name, w in trials:
        col = np.concatenate([zero, exp_col(w, tau)])
        X = np.column_stack([B, col])
        a, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = np.linalg.norm(y - X @ a)
        x3 = a[-1] * np.exp(1j * w * (t0 - 3) / MF)
        print(f"   {name:7s} w={w.real:.3f}{w.imag:+.3f}i  residual drop {100*(1-r/r0):5.1f}%  |X(+3M)| = {abs(x3):.2e}")
