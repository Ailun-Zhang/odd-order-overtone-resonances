'S3: drive shift vs overtone-truncation shift of a freely fitted omega_221, by fit start t0 and overtone cutoff N.'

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
from common import (W, OMEGA_C, MF, Z_CASES, Whitener, drive_from_z, exp_col, regular_col, nr_r3,
                    eight_tone_amplitudes)

det = sys.argv[1] if len(sys.argv) > 1 else "LISA"
zname = sys.argv[2] if len(sys.argv) > 2 else "ratio"
z = Z_CASES[zname]
o = drive_from_z(z)
amps = eight_tone_amplitudes()           # A_0..A_7 at +3 M_i
print("eight-tone amplitudes at +3M:", np.round(amps, 4))
print("|A_n|:", np.round(abs(amps), 3))
nr = nr_r3()
whref = Whitener(det, t0=3.0)
rho_unit = np.linalg.norm(whref(nr(whref.t)))

rows = []
for t0 in [3, 4, 5, 6, 8, 10, 12, 15, 20, 25]:
    wh = Whitener(det, t0=float(t0))
    tau3 = wh.tau_from(3.0)              # truth referenced at +3M
    s_drive = wh(o["C"] * exp_col(OMEGA_C, tau3))
    s_tones = [wh(amps[n] * exp_col(W[n], tau3)) for n in range(8)]
    for N in range(1, 6):
        cols = [wh(exp_col(W[n], wh.tau)) for n in range(N + 1)]
        # free-frequency design
        X = np.column_stack(cols + [wh(wh.tau * exp_col(W[1], wh.tau))])
        sc = np.linalg.norm(X, axis=0)
        Q, R = np.linalg.qr(X / sc, mode="reduced")
        invR = np.linalg.inv(R) / sc[:, None]
        sig_c = np.linalg.norm(invR[-1, :])
        c_drive = (invR @ (Q.conj().T @ s_drive))[-1]
        trunc = sum(s_tones[n] for n in range(N + 1, 8))
        c_tr = (invR @ (Q.conj().T @ trunc))[-1]
        thr_d = rho_unit * sig_c / abs(c_drive)
        thr_t = rho_unit * sig_c / abs(c_tr)
        # regular-basis design at fixed frequencies: K column R(tau_t0)
        Xk = np.column_stack(cols + [wh(regular_col(wh.tau))])
        sck = np.linalg.norm(Xk, axis=0)
        Qk, Rk = np.linalg.qr(Xk / sck, mode="reduced")
        invRk = np.linalg.inv(Rk) / sck[:, None]
        sig_K = np.linalg.norm(invRk[-1, :])
        K_drive = (invRk @ (Qk.conj().T @ s_drive))[-1]
        K_tr = (invRk @ (Qk.conj().T @ trunc))[-1]
        K_t0 = o["K"] * np.exp(-1j * OMEGA_C * (t0 - 3) / MF)     # drive transported to t0
        rows.append((t0, N, thr_d, thr_t, abs(c_tr / c_drive), np.angle(c_tr / c_drive, deg=True),
                     abs(K_drive / K_t0), rho_unit * sig_K / abs(K_t0), abs(K_tr / K_t0)))

print(f"\n{det}, z={zname} {z:.5f}; rho_RD defined on [3,60] M_i")
print(" t0  N   rho*_drive  rho*_trunc  |dw_tr/dw_dr|  arg   | K-fit: K_rec/K  rho*_K  |K_tr/K|")
for r in rows:
    print(f"{r[0]:3d} {r[1]:2d} {r[2]:11.1f} {r[3]:11.2f} {r[4]:13.3g} {r[5]:6.0f}   | {r[6]:7.4f} {r[7]:9.1f} {r[8]:9.3g}")
np.savetxt(Path(__file__).resolve().parent / f"s3_truncation_{det}_{zname}.txt", np.array(rows),
           header="t0 N rho_star_drive rho_star_trunc abs_ratio_trunc_drive arg_deg Krec_over_K rho_star_K "
                  "abs_Ktrunc_over_K ; content = acquisition 8-tone CCE fit at +3M (KY frame) + C v; rho_RD on [3,60]")
