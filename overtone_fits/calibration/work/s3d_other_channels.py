'S3d: does a model of all six cubic channels isolate the I0^2 conj(I0) drive? (LISA weighting, noiseless CCE)'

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
from common import W, OMEGA_C, A0, B_SPLIT_KY, Z_CASES, Whitener, drive_from_z, exp_col, nr_cce

B = B_SPLIT_KY
ZKY = {"00c1": 0.096999 + 0.039882j, "01c0": 0.340243 + 0.023463j, "01c1": 0.10768 + 0.018397j,
       "11c0": 0.120259 - 0.042836j, "11c1": 0.032206 - 0.014807j}
RATIO0 = {"00c1": 1.0, "01c0": 1.3723 + 0.0626j, "01c1": 1.1527 - 0.0728j, "11c0": 1.00014 + 0.00276j,
          "11c1": 1.1783 + 0.3983j}
par = {"0": (A0, W[0]), "1": (B, W[1])}


def tone(label, z):
    (a, wa), (b, wb), (c, wc) = par[label[0]], par[label[1]], par[label[3]]
    return z * a * b * np.conj(c), wa + wb - np.conj(wc)


o = drive_from_z(Z_CASES["ratio"])
cce, _ = nr_cce()
print("other-channel outgoing tones at +3M: |C_Q|, Omega_Q, |K_Q| = |Delta_Q C_Q| with Delta_Q to the target:")
targets = {"00c1": 2, "01c0": 2, "01c1": 3, "11c0": 3, "11c1": 4}
for q, z in ZKY.items():
    C, Om = tone(q, z)
    print(f"  {q}: |C| = {abs(C):.4f}, Omega = {Om:.5f}, |K| = {abs((Om - W[targets[q]]) * C):.4e}"
          f"  (00c0 ratio-case |K| = {abs(o['K']):.4e})")

print("\n t0 N | |c/c_drive| raw NR | minus 5 KY channels | minus 5 rescaled channels")
for t0 in [3, 4, 6]:
    wh = Whitener("LISA", t0=float(t0))
    tau3 = wh.tau_from(3.0)
    y = wh(cce(wh.t))
    sub_ky = sum(wh(tone(q, z)[0] * exp_col(tone(q, z)[1], tau3)) for q, z in ZKY.items())
    sub_rs = sum(wh(tone(q, z * RATIO0[q])[0] * exp_col(tone(q, z)[1], tau3)) for q, z in ZKY.items())
    yd = wh(o["C"] * exp_col(OMEGA_C, tau3))
    for N in range(1, 8):
        X = np.column_stack([wh(exp_col(W[n], wh.tau)) for n in range(N + 1)] + [wh(wh.tau * exp_col(W[1], wh.tau))])
        sc = np.linalg.norm(X, axis=0)
        Q, R = np.linalg.qr(X / sc, mode="reduced")
        invR = np.linalg.inv(R) / sc[:, None]
        c = lambda v: (invR @ (Q.conj().T @ v))[-1]
        cd = c(yd)
        print(f" {t0:2d} {N} | {abs(c(y)/cd):8.2f} | {abs(c(y - sub_ky)/cd):8.2f} | {abs(c(y - sub_rs)/cd):8.2f}")
