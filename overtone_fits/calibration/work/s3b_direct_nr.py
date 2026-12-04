'S3b: fit the NR waveform itself (no surrogate) with u_0..u_N + tau u1 under LISA weighting, by t0 and N.'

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
from common import W, OMEGA_C, Z_CASES, Whitener, drive_from_z, exp_col, nr_r3, nr_cce

det = sys.argv[1] if len(sys.argv) > 1 else "LISA"
z = Z_CASES[sys.argv[2] if len(sys.argv) > 2 else "ratio"]
o = drive_from_z(z)
cce, mf_cce = nr_cce()
r3 = nr_r3()
whref = Whitener(det, t0=3.0)
rho_unit = {"cce": np.linalg.norm(whref(cce(whref.t))), "extrapolated": np.linalg.norm(whref(r3(whref.t)))}
print("ratio of NR norms on [3,60] (CCE/extrapolated):", rho_unit["cce"] / rho_unit["extrapolated"])
print(" t0  N | |c_NR/c_drive| (CCE)  arg  | (ladder wf) |  rho*_drive  rho at which NR-fit shift = 1 sigma (CCE)")
out = []
for t0 in [3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30]:
    wh = Whitener(det, t0=float(t0))
    tau3 = wh.tau_from(3.0)
    s_drive = wh(o["C"] * exp_col(OMEGA_C, tau3))
    y_cce = wh(cce(wh.t))
    y_r3 = wh(r3(wh.t))
    for N in range(1, 8):
        X = np.column_stack([wh(exp_col(W[n], wh.tau)) for n in range(N + 1)] +
                            [wh(wh.tau * exp_col(W[1], wh.tau))])
        sc = np.linalg.norm(X, axis=0)
        Q, R = np.linalg.qr(X / sc, mode="reduced")
        invR = np.linalg.inv(R) / sc[:, None]
        sig_c = np.linalg.norm(invR[-1, :])
        c_d = (invR @ (Q.conj().T @ s_drive))[-1]
        c_cce = (invR @ (Q.conj().T @ y_cce))[-1]
        c_r3 = (invR @ (Q.conj().T @ y_r3))[-1]
        thr_d = rho_unit["cce"] * sig_c / abs(c_d)
        thr_nr = rho_unit["cce"] * sig_c / abs(c_cce)
        out.append((t0, N, abs(c_cce / c_d), np.angle(c_cce / c_d, deg=True), abs(c_r3 / c_d), thr_d, thr_nr))
        print(f"{t0:3d} {N:2d} | {abs(c_cce/c_d):12.3g} {np.angle(c_cce/c_d, deg=True):7.0f} | {abs(c_r3/c_d):9.3g} |"
              f" {thr_d:11.1f} {thr_nr:11.2f}")
np.savetxt(Path(__file__).resolve().parent / f"s3b_direct_nr_{det}.txt", np.array(out),
           header="t0 N abs(cNR/cdrive)_CCE arg_deg abs(cNR/cdrive)_r3wf rho_star_drive rho_star_NRshift; z as argv")
