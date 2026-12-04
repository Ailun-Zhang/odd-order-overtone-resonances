'populations S2a: h22-only Fisher thresholds of the 00c0 drive and of the family, grid t0 = 3..15 M_i, N = 1..7, five weightings.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from family import channels, family_drive, reg_col, ROOT  # noqa: E402
sys.path.insert(0, str((_RELEASE_ROOT / 'overtone_fits/calibration') / "work"))
from common import W, Whitener, exp_col, nr_cce  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
CH = channels("ratio", "split")
cce, _ = nr_cce()
T0S = [3, 4, 5, 6, 8, 10, 12, 15]
out = []
for det in ("white", "O5", "ET-D", "CE", "LISA"):
    wref = Whitener(det, t0=3.0, step=0.05, length=65536)
    rho_unit = np.linalg.norm(wref(cce(wref.t)))
    print(f"\n[{det}] 1-sigma rho_RD: 00c0 alone / family (gain); LISA also kappa-hat_NR (00c0, family)")
    for t0 in T0S:
        wh = Whitener(det, t0=float(t0), step=0.05, length=65536)
        tau3 = wh.tau_from(3.0)
        s00 = wh(CH["00c0"]["K"] * reg_col(CH["00c0"], tau3))
        y = wh(cce(wh.t))
        row = []
        for N in range(1, 8):
            X = np.column_stack([wh(exp_col(W[n], wh.tau)) for n in range(N + 1)])
            Q, _ = np.linalg.qr(X, mode="reduced")
            perp = lambda v: v - Q @ (Q.conj().T @ v)
            sf = wh(family_drive(CH, tau3, nmax=N))
            p00, pf, py = perp(s00), perp(sf), perp(y)
            t00 = rho_unit / np.linalg.norm(p00)
            tf = rho_unit / np.linalg.norm(pf)
            k00 = np.vdot(p00, py) / np.vdot(p00, p00)
            kf = np.vdot(pf, py) / np.vdot(pf, pf)
            row.append((N, t00, tf, k00, kf))
            out.append((det, t0, N, t00, tf, k00.real, k00.imag, kf.real, kf.imag))
        line = f"  t0={t0:2d}: " + " ".join(f"N{N}:{a:.0f}/{b:.0f}" for N, a, b, _, _ in row)
        print(line)
        if det == "LISA":
            print("          kappa_NR: " + " ".join(f"N{N}:{abs(c):.2g}/{abs(d):.2g}" for N, _, _, c, d in row))
np.savetxt(Path(__file__).resolve().parents[1] / "data" / "s2a_h22_grid.txt",
           np.array([[["white", "O5", "ET-D", "CE", "LISA"].index(r[0])] + list(r[1:]) for r in out]),
           header="det(0 white,1 O5,2 ET-D,3 CE,4 LISA) t0 N rho*_00c0 rho*_family kNR00_re kNR00_im kNRfam_re kNRfam_im",
           fmt="%.6g")
