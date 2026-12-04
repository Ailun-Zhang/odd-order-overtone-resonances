"""S3j: what is left in h32 after the joint (2,2)+(3,2) fit? Time-domain fit (uniform weights) + matrix pencil.

Joint model in the time domain on [t0, 60] M_i: (2,2,n<=N) with patterns (1, mu3), (3,2,n<n32) with (mu2, 1), DC in
both. The h32 residual is decomposed with a matrix pencil (Hua & Sarkar) into damped sinusoids; reported: frequency,
amplitude at t0 (transported to +3 M_i) for the strongest components, compared with Omega = 2w0 - conj(w0),
w221, (3,2,n) and the cross-family product I0 (3,2,0) conj(I0) at w320 + w220 - conj(w220).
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
P22 = [mixing(2, 2, CHI * W[n])[3] for n in range(8)]
P32 = [mixing(3, 2, CHI * w)[2] for w in M32]
MF = 0.952
cross = M32[0] + W[0] - np.conj(W[0])
print(f"Omega {OMEGA_C:.5f}; w221 {W[1]:.5f}; (3,2,n) {np.round(M32, 4)}; I0 (320) conj(I0) {cross:.5f}")


def pencil(y, dt, K):
    n = len(y)
    L = n // 3
    Y = np.array([y[i:i + L + 1] for i in range(n - L)])
    U, s, Vh = np.linalg.svd(Y, full_matrices=False)
    V = Vh[:K].conj().T
    V1, V2 = V[:-1], V[1:]
    z = np.linalg.eigvals(np.linalg.pinv(V1) @ V2)
    w = 1j * np.log(z) / dt
    Z = np.exp(-1j * np.outer(np.arange(n) * dt, w))
    a, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return w, a, s[:K + 4] / s[0]


for t0, N, n32 in [(3, 5, 6), (6, 5, 6), (8, 5, 6), (8, 4, 4)]:
    t = np.arange(t0, 60.0001, 0.1)
    tau = (t - t0) / MF
    cols22 = [exp_col(W[n], tau) for n in range(N + 1)] + [P32[k] * exp_col(M32[k], tau) for k in range(n32)]
    cols32 = [P22[n] * exp_col(W[n], tau) for n in range(N + 1)] + [exp_col(M32[k], tau) for k in range(n32)]
    one, zero = np.ones_like(tau, dtype=complex), np.zeros_like(tau, dtype=complex)
    X = np.vstack([np.column_stack(cols22 + [one, zero]), np.column_stack(cols32 + [zero, one])])
    y = np.concatenate([h22(t + shift), h32(t + shift)])
    a, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ a
    one_overtone, crosscheck = r[:len(t)], r[len(t):]
    print(f"\n t0={t0} N={N} n32={n32}: rms residual h22 {np.sqrt(np.mean(abs(one_overtone)**2)):.2e}, h32 "
          f"{np.sqrt(np.mean(abs(crosscheck)**2)):.2e} (h32 rms {np.sqrt(np.mean(abs(h32(t+shift))**2)):.2e})")
    w, amp, sv = pencil(crosscheck, 0.1 / MF, 6)
    order = np.argsort(-abs(amp))
    print("   singular values / s0:", np.round(sv, 4))
    for k in order:
        a3 = amp[k] * np.exp(1j * w[k] * (t0 - 3) / MF)
        tag = ""
        if abs(w[k] - OMEGA_C) < 0.03:
            tag = "  <- near Omega"
        elif abs(w[k] - W[1]) < 0.03:
            tag = "  <- near w221"
        elif abs(w[k] - cross) < 0.03:
            tag = "  <- near I0 (320) conj(I0)"
        print(f"   w = {w[k].real:+.4f}{w[k].imag:+.4f}i  |amp(t0)| = {abs(amp[k]):.2e}  |amp(+3M)| = {abs(a3):.2e}{tag}")
