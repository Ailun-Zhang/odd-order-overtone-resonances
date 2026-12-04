"""S3h: how much of the (2,2)/(3,2) angular lever arm a two-polarization detector keeps, by inclination.

For a nonprecessing remnant, h_{l,-2} = (-1)^l conj(h_{l2}); the complex strain h+ - i hx seen at inclination iota
(phi = 0) splits into a positive-frequency stream s+ = h22 Y22 + h32 Y32 and a negative-frequency stream whose
conjugate is c- = h22 Y2,-2 - h32 Y3,-2 (Y = spin-weighted -2Y_lm(iota, 0), real). With both polarizations measured
(LISA A and E, or a ground network) the two streams are separable, so each Kerr mode k with spherical pattern
(p22, p32) enters s+ with weight Y22 p22 + Y32 p32 and c- with Y2,-2 p22 - Y3,-2 p32; the cubic tone has pattern
pQ = (1, z32/z22). Model: (2,2,n<=N), (3,2,n<n32), DC per stream, plus the joint drive column; LISA weighting; the
SNR rho_RD(iota) is that of the full NR signal (both streams) on [3,60] M_i.
Outputs: rho*_drive(iota) (drive alone), K-hat_NR/K_pred(iota) and the rho at which its distance from the prediction
reaches 1 sigma, for KY's pQ3 and for the rotated pQ3 that matches NR (0.0723-0.2179i).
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
from common import W, OMEGA_C, CHI, Z_CASES, CALIBRATION_DATA, Whitener, drive_from_z, exp_col
from mixing import mixing

WORK = Path(__file__).resolve().parent
variant = "Lev6_R0267_SR"
o = drive_from_z(Z_CASES["ratio"])
an = np.load(CALIBRATION_DATA / f"analysis_0305_{variant}.npz")
raw = np.load(CALIBRATION_DATA / "waveforms" / f"0305_{variant}.npz")
shift, rot = float(an["corrected_peak_minus_native_M"]), complex(an["phase_to_ky"])
h22 = CubicSpline(raw["t"], raw["h22"] * rot)
h32 = CubicSpline(raw["t"], raw["h32"] * rot)
aux = list(csv.DictReader(open(WORK / "qnm_aux.csv", encoding="utf-8")))
M32 = [complex(float(r["w_h_re"]), float(r["w_h_im"])) for r in aux if int(r["ell"]) == 3]
P22 = [mixing(2, 2, CHI * W[n])[3] for n in range(8)]
P32 = [mixing(3, 2, CHI * w)[2] for w in M32]


def ylm(iota):
    c = np.cos(iota)
    y22 = np.sqrt(5 / (64 * np.pi)) * (1 + c) ** 2
    y2m2 = np.sqrt(5 / (64 * np.pi)) * (1 - c) ** 2
    y32 = np.sqrt(7 / (64 * np.pi)) * (1 + c) ** 2 * (3 * c - 2)
    y3m2 = np.sqrt(7 / (64 * np.pi)) * (1 - c) ** 2 * (3 * c + 2)
    return y22, y32, y2m2, y3m2


def run(iota, t0, N, n32, pQ3):
    y22, y32, y2m2, y3m2 = ylm(iota)
    wh = Whitener("LISA", t0=float(t0))
    tau, t = wh.tau, wh.t + shift
    wp = lambda p22, p32: (y22 * p22 + y32 * p32, y2m2 * p22 - y3m2 * p32)

    def J(series22, series32):        # stream vector from (h22-part, h32-part)
        return np.concatenate([wh(y22 * series22 + y32 * series32), wh(y2m2 * series22 - y3m2 * series32)])

    cols = [J(exp_col(W[n], tau), P22[n] * exp_col(W[n], tau)) for n in range(N + 1)]
    cols += [J(P32[k] * exp_col(M32[k], tau), exp_col(M32[k], tau)) for k in range(n32)]
    one = np.ones_like(tau, dtype=complex)
    cols += [np.concatenate([wh(one), 0 * wh(one)]), np.concatenate([0 * wh(one), wh(one)])]
    u1, vv = exp_col(W[1], tau), exp_col(OMEGA_C, tau)
    Dd = 1j * (OMEGA_C - W[1])
    cols.append(J((u1 - vv) / Dd, (P22[1] * u1 - pQ3 * vv) / Dd))
    X = np.column_stack(cols)
    y = J(h22(t), h32(t))
    v3 = o["C"] * exp_col(OMEGA_C, wh.tau_from(3.0))
    yd = J(v3, pQ3 * v3)
    sc = np.linalg.norm(X, axis=0)
    Q, R = np.linalg.qr(X / sc, mode="reduced")
    invR = np.linalg.inv(R) / sc[:, None]
    kNR, kD = (invR @ (Q.conj().T @ y))[-1], (invR @ (Q.conj().T @ yd))[-1]
    s = np.linalg.norm(invR[-1, :])
    wref = Whitener("LISA", t0=3.0)
    tr = wref.t + shift
    rho_unit = np.linalg.norm(np.concatenate([wref(y22 * h22(tr) + y32 * h32(tr)),
                                              wref(y2m2 * h22(tr) - y3m2 * h32(tr))]))
    return kNR / kD, rho_unit * s / abs(kD), rho_unit * s / abs(kNR - kD)


CONF = ([tuple(int(x) for x in c.split(":")) for c in sys.argv[1].split(",")] if len(sys.argv) > 1
        else [(3, 5, 2), (3, 5, 3), (4, 5, 3), (6, 5, 3)])
INCS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 30, 45, 60, 75, 90]
print(" iota  pQ3        t0 N n32 | K-hat_NR/K_pred     rho*_drive  rho(|K-hat - K_pred| = 1 sigma)")
rows = []
for pq_name, pQ3 in [("KY", 0.21551 - 0.01284j), ("rot", 0.0723 - 0.2179j)]:
    for iota_deg in INCS:
        for t0, N, n32 in CONF:
            q, rd, rdiff = run(np.radians(iota_deg), t0, N, n32, pQ3)
            rows.append((pq_name, iota_deg, t0, N, n32, q.real, q.imag, rd, rdiff))
            print(f" {iota_deg:4d}  {pq_name:4s}  {t0:2d} {N} {n32}  | {q.real:+7.3f}{q.imag:+7.3f}i  {rd:10.0f}  {rdiff:10.0f}")
with open(WORK / ("s3h_inclination.csv" if len(sys.argv) < 2 else "s3h_inclination_deep.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["pQ3", "iota_deg", "t0", "N", "n32", "ratio_re", "ratio_im", "rho_star_drive", "rho_star_diff"])
    w.writerows(rows)
