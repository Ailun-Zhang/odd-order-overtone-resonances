"""S1: reproduce the SM forecast numbers from z alone (drive, shift, |C/B|, tab:frequency thresholds).

Threshold for the free-omega_221 shift (SM tab:frequency): project the unit outgoing tone v onto the fit columns
X = [u1, (u0, u2..), tau u1]; c = coefficient of tau u1; the shift is dw = i C c / B_fit and its Fisher error is
sigma_c / |B_fit|, so rho_* = rho_RD * sigma_c / (|C| |c|) with rho_RD = ||W(H_NR)|| on [3, 60] M_i: B cancels and
rho_* scales exactly as 1/|z| (circular complex noise).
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
from common import (W, OMEGA_C, DELTA, BD, P, Z_CASES, R_RATIO, MF, Whitener, drive_from_z, exp_col, nr_r3)

print("Delta =", DELTA, "(SM 0.01167719+0.00191106i), d =", abs(DELTA) / -W[1].imag)
print("P =", P, "|P| =", abs(P))
for name, z in Z_CASES.items():
    o = drive_from_z(z)
    print(f"[{name}] z={z:.6f} |z|={abs(z):.5f} K={o['K']:.8f} |K|={abs(o['K']):.6e} C/B={o['CB']:.5f} "
          f"|C/B|={abs(o['CB']):.5f} iK/Bd={o['shift']:.8f} dfreq={100*o['dfreq']:.4f}% dgamma={100*o['dgamma']:.4f}%")
print("SM targets: ratio K=0.00065925-0.00254270i, iK/Bd=-0.00107171+0.00077608i, |C/B|=0.1034;"
      " fixed K=0.00045423-0.00183820i |C/B|=0.0762; KY K=0.00041678-0.00137153i")

CONFIGS = {"221 only": [1], "220+221": [1, 0], "220-224": [1, 0, 2, 3, 4]}
TABLE = {"white": (206, 411, 6947), "O5": (223, 447, 7895), "ET-D": (226, 453, 8025),
         "CE": (218, 437, 7664), "LISA": (236, 475, 8544)}
nr = nr_r3()
zr = Z_CASES["ratio"]
Cr = drive_from_z(zr)["C"]
out = []
for det in ["white", "O5", "ET-D", "CE", "LISA"]:
    wh = Whitener(det)
    rho_unit = np.linalg.norm(wh(nr(wh.t)))           # rho_RD of the NR waveform (arbitrary scale)
    yv = wh(exp_col(OMEGA_C, wh.tau))
    row = []
    for label, ns in CONFIGS.items():
        cols = [wh(exp_col(W[n], wh.tau)) for n in ns] + [wh(wh.tau * exp_col(W[1], wh.tau))]
        X = np.column_stack(cols)
        sc = np.linalg.norm(X, axis=0)
        Q, R = np.linalg.qr(X / sc, mode="reduced")
        invR = np.linalg.inv(R) / sc[:, None]
        coef = invR @ (Q.conj().T @ yv)
        sig_c = np.linalg.norm(invR[-1, :])
        thr = rho_unit * sig_c / (abs(Cr) * abs(coef[-1]))
        row.append(thr)
        if det == "LISA" and label == "220+221":
            dw = 1j * Cr * coef[-1] / BD
            print(f"LISA 220+221: projected dw (dressed) = {dw:.8f}; sigma_w*rho = {rho_unit*sig_c/abs(BD):.4f}; "
                  f"c_tu1(v) = {coef[-1]:.6f}")
        if det == "O5" and label == "220+221":
            print(f"O5 220+221: sigma_w*rho (|B_d|) = {rho_unit*sig_c/abs(BD):.4f}, (|B_KY|=2.0756) "
                  f"{rho_unit*sig_c/2.0756351915415108:.4f}  [SM: 0.567]")
        if det == "O5" and label == "220-224":
            print(f"O5 220-224: sigma_w*rho (|B_KY|) = {rho_unit*sig_c/2.0756351915415108:.4f}  [SM: 10.49]")
    tab = TABLE[det]
    print(f"{det:6s} thresholds (ratio z): " + "  ".join(f"{a:8.1f} [SM {b}] ({100*(a/b-1):+.2f}%)"
                                                        for a, b in zip(row, tab)))
    out.append((det, *row))
np.savetxt(Path(__file__).resolve().parents[1] / "work" / "s1_thresholds_ratio.txt",
           np.array([r[1:] for r in out]), header="rows " + ",".join(r[0] for r in out) +
           "; cols 221only, 220+221, 220-224; rho_RD at 1 sigma for z_ratio; scale as |z_ratio|/|z|")
