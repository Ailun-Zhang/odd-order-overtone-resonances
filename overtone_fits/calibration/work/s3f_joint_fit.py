'S3f: joint h22 + h32 fit with spheroidal-spherical mixing fixed (no free leakage amplitudes), LISA weighting.'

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
from common import W, OMEGA_C, CHI, Z_CASES, CALIBRATION_DATA, Whitener, drive_from_z, exp_col
from mixing import mixing

WORK = Path(__file__).resolve().parent
variant = sys.argv[1] if len(sys.argv) > 1 else "Lev6_R0267_SR"
z = (Z_CASES[sys.argv[2]] if sys.argv[2] in Z_CASES else complex(*map(float, sys.argv[2].split(",")))) if len(sys.argv) > 2 else Z_CASES["ratio"]
lam = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
KMODE = sys.argv[4] if len(sys.argv) > 4 else "tau"     # "tau" (free omega_221) or "R" (joint drive column)
o = drive_from_z(z)
PQ3 = 0.21551 - 0.01284j
if len(sys.argv) > 5:
    PQ3 = complex(*map(float, sys.argv[5].split(",")))
DET = sys.argv[6] if len(sys.argv) > 6 else "LISA"
NLIST = ([(int(k), 0) for k in sys.argv[7].split(",")] if len(sys.argv) > 7
         else ((2, 0), (3, 0), (2, 2), (3, 2)))

an = np.load(CALIBRATION_DATA / f"analysis_0305_{variant}.npz")
raw = np.load(CALIBRATION_DATA / "waveforms" / f"0305_{variant}.npz")
shift, rot = float(an["corrected_peak_minus_native_M"]), complex(an["phase_to_ky"])
h22 = CubicSpline(raw["t"], raw["h22"] * rot)
h32 = CubicSpline(raw["t"], raw["h32"] * rot)
aux = list(csv.DictReader(open(WORK / "qnm_aux.csv", encoding="utf-8")))
MIR = [complex(float(r["w_h_re"]), float(r["w_h_im"])) for r in aux if int(r["m"]) == -2]
M32 = [complex(float(r["w_h_re"]), float(r["w_h_im"])) for r in aux if int(r["ell"]) == 3]
P22 = [mixing(2, 2, CHI * W[n])[3] for n in range(8)]
P32 = [mixing(3, 2, CHI * w)[2] for w in M32]
print(f"variant {variant}, lam {lam}, pQ3 {PQ3}, det {DET}; mu3(22n) = {np.round(P22[:3], 4)}; mu2(32n) = {np.round(P32, 4)}")

whref = Whitener(DET, t0=3.0)
rho_unit = np.linalg.norm(whref(h22(whref.t + shift)))


def run(t0, N, n32, nmir, dc=True):
    wh = Whitener(DET, t0=float(t0))
    tau, t = wh.tau, wh.t + shift
    J = lambda a, b: np.concatenate([wh(a), lam * wh(b)])
    cols = [J(exp_col(W[n], tau), P22[n] * exp_col(W[n], tau)) for n in range(N + 1)]
    cols += [J(P32[k] * exp_col(M32[k], tau), exp_col(M32[k], tau)) for k in range(n32)]
    cols += [J(exp_col(MIR[k], tau), 0 * tau) for k in range(nmir)]
    if dc:
        one = np.ones_like(tau, dtype=complex)
        cols += [J(one, 0 * one), J(0 * one, one)]
    if KMODE == "tau":                       # free omega_221 tangent with the 221 pattern
        tu1 = tau * exp_col(W[1], tau)
        last = J(tu1, P22[1] * tu1)
    else:                                    # joint regular column R = (p1 u1 - pQ v)/D at fixed frequencies
        u1, vv = exp_col(W[1], tau), exp_col(OMEGA_C, tau)
        last = J((u1 - vv) / (1j * (OMEGA_C - W[1])), (P22[1] * u1 - PQ3 * vv) / (1j * (OMEGA_C - W[1])))
    X = np.column_stack(cols + [last])
    y = J(h22(t), h32(t))
    v = o["C"] * exp_col(OMEGA_C, wh.tau_from(3.0))
    yd = J(v, PQ3 * v)
    sc = np.linalg.norm(X, axis=0)
    Q, R = np.linalg.qr(X / sc, mode="reduced")
    invR = np.linalg.inv(R) / sc[:, None]
    cNR, cD = (invR @ (Q.conj().T @ y))[-1], (invR @ (Q.conj().T @ yd))[-1]
    s = np.linalg.norm(invR[-1, :])
    resid = y - X @ (invR @ (Q.conj().T @ y))
    return cNR / cD, rho_unit * s / abs(cNR), rho_unit * s / abs(cD), np.linalg.norm(resid) / np.linalg.norm(y)


out = []
print(" t0 N n32 nmir | c_NR/c_drive        |.|   rho*_NR  rho*_drive  rel.resid")
for t0 in (3, 4, 6, 8):
    for N in ((5,) if len(sys.argv) > 7 else (3, 4, 5, 6, 7)):
        for n32, nmir in NLIST:
            q, rn, rd, res = run(t0, N, n32, nmir)
            out.append((variant, lam, t0, N, n32, nmir, q.real, q.imag, rn, rd, res))
            print(f" {t0:2d} {N} {n32}   {nmir}   | {q.real:+7.3f}{q.imag:+7.3f}i {abs(q):6.2f} {rn:9.0f} {rd:10.0f}  {res:.2e}")
with open(WORK / f"s3f_joint_{variant}_lam{lam:g}_{KMODE}_{DET}_pq{abs(PQ3):.3f}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["variant", "lam", "t0", "N", "n32", "nmir", "ratio_re", "ratio_im", "rho_star_NR", "rho_star_drive",
                "rel_resid"])
    w.writerows(out)
