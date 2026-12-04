'populations S2b: the resonant cubic family in the joint h22 + h32 fit of SXS:BBH:0305 (superrest CCE), deep (3,2) tower.'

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
from family import channels, transport, joint_col, outgoing, ROOT

sys.path.insert(0, str((_RELEASE_ROOT / 'overtone_fits/calibration') / "work"))
from common import W, CHI, CALIBRATION_DATA, Whitener, exp_col  # noqa: E402
from mixing import mixing  # noqa: E402

case = sys.argv[1] if len(sys.argv) > 1 else "ratio"
pqmode = sys.argv[2] if len(sys.argv) > 2 else "ky"
variant = sys.argv[3] if len(sys.argv) > 3 else "Lev6_R0267_SR"
from family import direct_values  # noqa: E402
CH = channels("ratio" if case == "direct" else case, "split", direct_values() if case == "direct" else None)
if pqmode == "nrpq":
    CH["00c0"]["pQ3"] = (0.113 - 0.104j) if case == "ratio" else (0.146 - 0.168j)
    CH["00c0"]["C32"] = CH["00c0"]["pQ3"] * CH["00c0"]["C22"]
WK = (_RELEASE_ROOT / 'overtone_fits/calibration') / "work"
an = np.load(CALIBRATION_DATA / f"analysis_0305_{variant}.npz")
raw = np.load(CALIBRATION_DATA / "waveforms" / f"0305_{variant}.npz")
shift, rot = float(an["corrected_peak_minus_native_M"]), complex(an["phase_to_ky"])
h22 = CubicSpline(raw["t"], raw["h22"] * rot)
h32 = CubicSpline(raw["t"], raw["h32"] * rot)
aux = list(csv.DictReader(open(WK / "qnm_aux.csv", encoding="utf-8")))
M32 = [complex(float(r["w_h_re"]), float(r["w_h_im"])) for r in aux if int(r["ell"]) == 3]
M32 = [w for _, w in sorted(zip([int(r["n"]) for r in aux if int(r["ell"]) == 3], M32))]
P22 = [mixing(2, 2, CHI * W[n])[3] for n in range(8)]
P32 = [mixing(3, 2, CHI * w)[2] for w in M32]
whref = Whitener("LISA", t0=3.0)
rho_unit = np.linalg.norm(whref(h22(whref.t + shift)))
print(f"couplings {case}, 00c0 pattern {pqmode} (pQ3 = {CH['00c0']['pQ3']:.4f}), variant {variant}, "
      f"(3,2) tones available: {len(M32)}")


def lsq(X, y):
    sc = np.linalg.norm(X, axis=0)
    Q, R = np.linalg.qr(X / sc, mode="reduced")
    invR = np.linalg.inv(R) / sc[:, None]
    return invR @ (Q.conj().T @ y), np.linalg.norm(invR, axis=1)


def run(t0, N, n32):
    wh = Whitener("LISA", t0=float(t0))
    tau, t, tau3 = wh.tau, wh.t + shift, wh.tau_from(3.0)
    J = lambda a, b: np.concatenate([wh(a), wh(b)])
    base = [J(exp_col(W[n], tau), P22[n] * exp_col(W[n], tau)) for n in range(N + 1)]
    base += [J(P32[k] * exp_col(M32[k], tau), exp_col(M32[k], tau)) for k in range(n32)]
    one = np.ones_like(tau, dtype=complex)
    base += [J(one, 0 * one), J(0 * one, one)]
    col = {q: J(*joint_col(c, tau)) for q, c in CH.items()}
    Kt = {q: transport(c, t0) for q, c in CH.items()}
    y = J(h22(t), h32(t))
    out = {}
    b, s = lsq(np.column_stack(base + [col["00c0"]]), y)
    out["M0"] = (b[-1] / Kt["00c0"], rho_unit * s[-1] / abs(Kt["00c0"]))
    ysub = y - sum(J(*outgoing(c, tau3)) for q, c in CH.items() if q != "00c0")
    b, s = lsq(np.column_stack(base + [col["00c0"]]), ysub)
    out["M1"] = (b[-1] / Kt["00c0"], rho_unit * s[-1] / abs(Kt["00c0"]))
    fam = sum(Kt[q] * col[q] for q, c in CH.items() if c["nt"] <= N)
    b, s = lsq(np.column_stack(base + [fam]), y)
    out["M3"] = (b[-1], rho_unit * s[-1])
    fam5 = sum(Kt[q] * col[q] for q, c in CH.items() if c["nt"] <= N and q != "00c0")
    b, s = lsq(np.column_stack(base + [col["00c0"], fam5]), y)
    out["M3b"] = (b[-2] / Kt["00c0"], b[-1], rho_unit * s[-2] / abs(Kt["00c0"]), rho_unit * s[-1])
    return out


rows = []
print(" t0 N n32 | M0 K00/pred (rho*) | M1 K00/pred | M3 kappa_family (rho*) | M3b K00/pred, kappa_other5 (rho*_5)")
for t0 in (3, 4, 6, 8, 10):
    for N in (5, 6, 7):
        for n32 in (4, 5, 6):
            o = run(t0, N, n32)
            m0, m1, m3, m3b = o["M0"], o["M1"], o["M3"], o["M3b"]
            print(f" {t0:2d} {N} {n32}  | {m0[0].real:+.2f}{m0[0].imag:+.2f}i ({m0[1]:6.0f}) | {m1[0].real:+.2f}"
                  f"{m1[0].imag:+.2f}i | {m3[0].real:+.3f}{m3[0].imag:+.3f}i ({m3[1]:6.0f}) | {m3b[0].real:+.2f}"
                  f"{m3b[0].imag:+.2f}i, {m3b[1].real:+.2f}{m3b[1].imag:+.2f}i ({m3b[3]:6.0f})")
            rows.append([t0, N, n32, m0[0].real, m0[0].imag, m0[1], m1[0].real, m1[0].imag, m3[0].real, m3[0].imag,
                         m3[1], m3b[0].real, m3b[0].imag, m3b[1].real, m3b[1].imag, m3b[2], m3b[3]])
OUT = Path(__file__).resolve().parents[1] / "data" / f"s2b_family_joint_{case}_{pqmode}_{variant}.csv"
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["t0", "N", "n32", "M0_re", "M0_im", "M0_rhostar", "M1_re", "M1_im", "kappa_re", "kappa_im",
                "kappa_rhostar", "M3b_K00_re", "M3b_K00_im", "M3b_k5_re", "M3b_k5_im", "M3b_K00_rhostar", "M3b_k5_rhostar"])
    w.writerows(rows)
print("written", OUT)
