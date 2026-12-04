"""Test how missing linear modes in the NR strain affect the overtone-frequency shift."""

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
from common import W, OMEGA_C, Z_CASES, Whitener, drive_from_z, exp_col, nr_cce

WORK = Path(__file__).resolve().parent
variant = sys.argv[1] if len(sys.argv) > 1 else "Lev6_R0267_SR"
z = Z_CASES[sys.argv[2]] if len(sys.argv) > 2 else Z_CASES["ratio"]
o = drive_from_z(z)
cce, _ = nr_cce(variant)
aux = list(csv.DictReader(open(WORK / "qnm_aux.csv", encoding="utf-8")))
MIR = [complex(float(r["w_h_re"]), float(r["w_h_im"])) for r in aux if int(r["m"]) == -2]
M32 = [complex(float(r["w_h_re"]), float(r["w_h_im"])) for r in aux if int(r["ell"]) == 3]
dMIR = [complex(float(r["dw_h_dchi_re"]), float(r["dw_h_dchi_im"])) for r in aux if int(r["m"]) == -2]
dM32 = [complex(float(r["dw_h_dchi_re"]), float(r["dw_h_dchi_im"])) for r in aux if int(r["ell"]) == 3]
DW22 = [0.43393254163517875 + 0.03636494995102273j, 0.463758523350562 + 0.11562451031239998j,
        0.5109485400242587 + 0.2112087940448803j, 0.5498402699226395 + 0.3259617393399392j,
        0.5503053060890951 + 0.4825597057158578j, 0.5826498637198568 + 0.7126058933605446j]
DW22 += [DW22[-1] + (DW22[-1] - DW22[-2]), DW22[-1] + 2 * (DW22[-1] - DW22[-2])]  # n=6,7: linear extrapolation


def model_freqs(N, opts):
    fr = [(W[n], DW22[n]) for n in range(N + 1)]
    fr += [(MIR[k], dMIR[k]) for k in range(opts.get("mir", 0))]
    fr += [(M32[k], dM32[k]) for k in range(opts.get("m32", 0))]
    return fr


def analyse(wh, y, yd, N, opts):
    tau = wh.tau
    fr = model_freqs(N, opts)
    cols = [wh(exp_col(w, tau)) for w, _ in fr]
    if opts.get("dc"):
        cols.append(wh(np.ones_like(tau, dtype=complex)))
    if opts.get("fund"):
        cols.append(wh(tau * exp_col(W[0], tau)))
    tu1 = wh(tau * exp_col(W[1], tau))
    Xc = np.column_stack(cols + [tu1])
    if not opts.get("rem"):
        sc = np.linalg.norm(Xc, axis=0)
        Q, R = np.linalg.qr(Xc / sc, mode="reduced")
        invR = np.linalg.inv(R) / sc[:, None]
        cNR = (invR @ (Q.conj().T @ y))[-1]
        cD = (invR @ (Q.conj().T @ yd))[-1]
        s = np.linalg.norm(invR[-1, :])
        return cNR, cD, s, s
    # remnant free: real parameters; tangents use amplitudes of the complex fit of the NR waveform
    a, *_ = np.linalg.lstsq(Xc, y, rcond=None)
    dlnM = sum(a[k] * wh(1j * w * tau * exp_col(w, tau)) for k, (w, _) in enumerate(fr))
    dchi = sum(a[k] * wh(-1j * tau * dw * exp_col(w, tau)) for k, (w, dw) in enumerate(fr))
    J = []
    for c in cols + [tu1]:
        J += [c, 1j * c]
    J = np.column_stack(J[:-2] + [dlnM, dchi] + J[-2:])
    Jr = np.vstack([J.real, J.imag])
    sc = np.linalg.norm(Jr, axis=0)
    Q, R = np.linalg.qr(Jr / sc, mode="reduced")
    invR = np.linalg.inv(R) / sc[:, None]
    th = lambda v: invR @ (Q.T @ np.concatenate([v.real, v.imag]))
    tNR, tD = th(y), th(yd)
    cNR, cD = complex(tNR[-2], tNR[-1]), complex(tD[-2], tD[-1])
    cov = (invR @ invR.T)[-2:, -2:]
    along = lambda c: np.sqrt(np.array([c.real, c.imag]) @ cov @ np.array([c.real, c.imag])) / abs(c)
    return cNR, cD, along(cNR), along(cD)


MODELS = [("base", {}), ("+dc", {"dc": 1}), ("+mir2", {"mir": 2}), ("+m32_2", {"m32": 2}), ("+fund", {"fund": 1}),
          ("+rem", {"rem": 1}), ("+mir2+m32_2+dc", {"mir": 2, "m32": 2, "dc": 1}),
          ("all", {"mir": 2, "m32": 2, "dc": 1, "fund": 1, "rem": 1}),
          ("all+mir4+m32_4", {"mir": 4, "m32": 4, "dc": 1, "fund": 1, "rem": 1})]
whref = Whitener("LISA", t0=3.0)
rho_unit = np.linalg.norm(whref(cce(whref.t)))
out = []
print(f"variant {variant}; z = {z:.5f}")
print(f"{'model':>16s} t0 |" + "".join(f"   N={N}: ratio  rho*_NR  rho*_dr |" for N in (4, 5, 6, 7)))
for t0 in (3, 4, 6):
    wh = Whitener("LISA", t0=float(t0))
    y = wh(cce(wh.t))
    yd = wh(o["C"] * exp_col(OMEGA_C, wh.tau_from(3.0)))
    for name, opts in MODELS:
        line = f"{name:>16s} {t0:2d} |"
        for N in (4, 5, 6, 7):
            cNR, cD, sNR, sD = analyse(wh, y, yd, N, opts)
            r_nr, r_d = rho_unit * sNR / abs(cNR), rho_unit * sD / abs(cD)
            line += f" {abs(cNR/cD):9.2f} {r_nr:8.0f} {r_d:8.0f} |"
            out.append((variant, name, t0, N, abs(cNR / cD), np.degrees(np.angle(cNR / cD)), r_nr, r_d))
        print(line)
with open(WORK / f"s3e_content_{variant}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["variant", "model", "t0", "N", "ratio_abs", "ratio_arg_deg", "rho_star_NR", "rho_star_drive"])
    w.writerows(out)
