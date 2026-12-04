"""Fit the resonant cubic family in the joint h22 + h32 fit of SXS:BBH:0305 (superrest CCE).

Family from KY Table I at chi* (spherical (2,2) and (3,2) couplings Z22_Q, Z32_Q; inputs/khera_yang_2610.20547_table1.md),
parents A0, B = B_split_KY at +3 M_i (KY frame), C_Q = Z_Q P_Q with P_Q = A_a A_b conj(A_c), Omega_Q = w_a + w_b - conj(w_c),
target n_t = a + b + c + 1. Optional coupling correction: x tab:channels chi = 0 ratio (same factor on Z22 and Z32).
Models (joint, LISA weighting, base = (2,2,n<=N) with pattern (1, mu3), (3,2,n<n32) with (mu2, 1), DC in both):
  M0 base + 00c0 joint drive column (free K)                         -> K00/K00_pred
  M1 M0 after subtracting the other five channels (fixed templates)   -> K00/K00_pred
  M2 base + six joint drive columns (free K_Q)                        -> K_Q/K_Q,pred
  M3 base + one column sum_Q K_Q,pred R_Q (kappa test)                -> kappa (GR: 1 for the couplings used)
Joint drive column of channel Q: R_Q = (p_nt u_nt - pQ_Q v_Q)/D_Q, p = (h22, h32) patterns, D_Q = i(Omega_Q - w_nt).
Usage: python s3g_family_joint.py [KY|corr] [variant]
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
from common import W, CHI, A0, B_SPLIT_KY, CALIBRATION_DATA, Whitener, exp_col
from mixing import mixing

WORK = Path(__file__).resolve().parent
couple = sys.argv[1] if len(sys.argv) > 1 else "KY"
variant = sys.argv[2] if len(sys.argv) > 2 else "Lev6_R0267_SR"
Z22 = {"00c0": 0.233595 + 0.065330j, "00c1": 0.096999 + 0.039882j, "01c0": 0.340243 + 0.023463j,
       "01c1": 0.107680 + 0.018397j, "11c0": 0.120259 - 0.042836j, "11c1": 0.032206 - 0.014807j}
Z32 = {"00c0": 0.051180 + 0.011079j, "00c1": 0.015839 - 0.007880j, "01c0": 0.067618 - 0.014396j,
       "01c1": 0.016792 - 0.027034j, "11c0": 0.011103 - 0.027085j, "11c1": 0.008578 - 0.015086j}
RATIO0 = {"00c0": 1.83091 - 0.07571j, "00c1": 1.0, "01c0": 1.3723 + 0.0626j, "01c1": 1.1527 - 0.0728j,
          "11c0": 1.00014 + 0.00276j, "11c1": 1.1783 + 0.3983j}
if couple == "corr":
    Z22 = {q: z * RATIO0[q] for q, z in Z22.items()}
    Z32 = {q: z * RATIO0[q] for q, z in Z32.items()}
AMP = {"0": (A0, W[0]), "1": (B_SPLIT_KY, W[1])}
CH = {}
for q in Z22:
    (aa, wa), (ab, wb), (ac, wc) = AMP[q[0]], AMP[q[1]], AMP[q[3]]
    P = aa * ab * np.conj(ac)
    nt = int(q[0]) + int(q[1]) + int(q[3]) + 1
    Om = wa + wb - np.conj(wc)
    CH[q] = dict(C22=Z22[q] * P, C32=Z32[q] * P, Om=Om, nt=nt, D=1j * (Om - W[nt]), pQ3=Z32[q] / Z22[q])
    CH[q]["K"] = -CH[q]["D"] * CH[q]["C22"]
an = np.load(CALIBRATION_DATA / f"analysis_0305_{variant}.npz")
raw = np.load(CALIBRATION_DATA / "waveforms" / f"0305_{variant}.npz")
shift, rot = float(an["corrected_peak_minus_native_M"]), complex(an["phase_to_ky"])
h22 = CubicSpline(raw["t"], raw["h22"] * rot)
h32 = CubicSpline(raw["t"], raw["h32"] * rot)
aux = list(csv.DictReader(open(WORK / "qnm_aux.csv", encoding="utf-8")))
M32 = [complex(float(r["w_h_re"]), float(r["w_h_im"])) for r in aux if int(r["ell"]) == 3]
P22 = [mixing(2, 2, CHI * W[n])[3] for n in range(8)]
P32 = [mixing(3, 2, CHI * w)[2] for w in M32]
whref = Whitener("LISA", t0=3.0)
rho_unit = np.linalg.norm(whref(h22(whref.t + shift)))
print(f"couplings {couple}, variant {variant}")
for q, c in CH.items():
    print(f"  {q}: n_t={c['nt']} Omega={c['Om']:.5f} |C22|={abs(c['C22']):.4f} |C32|={abs(c['C32']):.4f} "
          f"|K|={abs(c['K']):.3e} pQ3={c['pQ3']:.4f} (target leakage {P22[c['nt']]:.4f})")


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

    def rcol(q):                     # joint drive column referenced at t0 (coefficient = K at t0)
        c = CH[q]
        u, v = exp_col(W[c["nt"]], tau), exp_col(c["Om"], tau)
        return J((u - v) / c["D"], (P22[c["nt"]] * u - c["pQ3"] * v) / c["D"])

    def Kt0(q):                      # predicted K transported from +3 M_i to t0
        return CH[q]["K"] * np.exp(-1j * CH[q]["Om"] * (t0 - 3) / 0.952)

    def template(q):                 # predicted channel signal (outgoing tones) in both harmonics
        c = CH[q]
        v3 = exp_col(c["Om"], tau3)
        return J(c["C22"] * v3, c["C32"] * v3)

    y = J(h22(t), h32(t))
    out = {}
    b, s = lsq(np.column_stack(base + [rcol("00c0")]), y)
    out["M0"] = (b[-1] / Kt0("00c0"), rho_unit * s[-1] / abs(Kt0("00c0")))
    ysub = y - sum(template(q) for q in CH if q != "00c0")
    b, s = lsq(np.column_stack(base + [rcol("00c0")]), ysub)
    out["M1"] = (b[-1] / Kt0("00c0"), rho_unit * s[-1] / abs(Kt0("00c0")))
    if N >= 4:
        b, s = lsq(np.column_stack(base + [rcol(q) for q in CH]), y)
        out["M2"] = [(q, b[len(base) + i] / Kt0(q), rho_unit * s[len(base) + i] / abs(Kt0(q))) for i, q in enumerate(CH)]
    fam = sum(Kt0(q) * rcol(q) for q in CH if CH[q]["nt"] <= N)
    b, s = lsq(np.column_stack(base + [fam]), y)
    out["M3"] = (b[-1], rho_unit * s[-1])
    return out


rows = []
for t0 in (3, 4, 6, 8):
    for N in (4, 5, 6, 7):
        for n32 in (2, 3):
            o = run(t0, N, n32)
            m0, m1, m3 = o["M0"], o["M1"], o["M3"]
            line = (f"t0={t0} N={N} n32={n32} | M0 {m0[0].real:+.2f}{m0[0].imag:+.2f}i | M1 {m1[0].real:+.2f}"
                    f"{m1[0].imag:+.2f}i | kappa {m3[0].real:+.3f}{m3[0].imag:+.3f}i (rho* {m3[1]:.0f}) | M2 ")
            line += " ".join(f"{q}:{r.real:+.2f}{r.imag:+.2f}i" for q, r, _ in o.get("M2", []))
            print(line)
            rows.append([t0, N, n32, m0[0].real, m0[0].imag, m1[0].real, m1[0].imag, m3[0].real, m3[0].imag, m3[1]]
                        + sum(([r.real, r.imag, rr] for _, r, rr in o.get("M2", [])), []))
with open(WORK / f"s3g_family_{couple}_{variant}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["t0", "N", "n32", "M0_re", "M0_im", "M1_re", "M1_im", "kappa_re", "kappa_im", "kappa_rho_star"]
               + sum(([f"{q}_re", f"{q}_im", f"{q}_rhostar"] for q in CH), []))
    w.writerows(rows)
