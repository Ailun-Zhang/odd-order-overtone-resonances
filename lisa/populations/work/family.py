'populations S1: template of the resonant cubic family of the (2,2) ladder at chi* = 0.692085 (SXS:BBH:0305 remnant).'
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import re
import sys
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent
ROOT = WORK.parents[1]
sys.path.insert(0, str((_RELEASE_ROOT / 'overtone_fits/calibration') / "work"))
from common import W, CHI, MF, A0, B_SPLIT_KY, BD, eight_tone_amplitudes  # noqa: E402
from mixing import mixing  # noqa: E402

LABELS = ["00c0", "00c1", "01c0", "01c1", "11c0", "11c1"]
# Khera & Yang Table I at chi_f = 0.692085 (M_f^2 Z^Q_l2), spherical (2,2), (3,2), (4,2)
Z22_KY = {"00c0": 0.233595 + 0.065330j, "00c1": 0.096999 + 0.039882j, "01c0": 0.340243 + 0.023463j,
          "01c1": 0.107680 + 0.018397j, "11c0": 0.120259 - 0.042836j, "11c1": 0.032206 - 0.014807j}
Z32_KY = {"00c0": 0.051180 + 0.011079j, "00c1": 0.015839 - 0.007880j, "01c0": 0.067618 - 0.014396j,
          "01c1": 0.016792 - 0.027034j, "11c0": 0.011103 - 0.027085j, "11c1": 0.008578 - 0.015086j}
Z42_KY = {"00c0": 0.005156 + 0.002817j, "00c1": -0.000341 + 0.002315j, "01c0": 0.005318 + 0.000932j,
          "01c1": -0.002213 + 0.005107j, "11c0": -0.001928 - 0.000490j, "11c1": -0.002467 + 0.002823j}
# our chi = 0 couplings / KY Fig. 3 at chi = 0 (SM tab:channels); 00c0 to the digits used by calibration (R_RATIO)
RATIO0 = {"00c0": 1.83091 - 0.07571j, "00c1": 1.0000000 + 0.0000001j, "01c0": 1.3723 + 0.0626j,
          "01c1": 1.1527 - 0.0728j, "11c0": 1.00014 + 0.00276j, "11c1": 1.1783 + 0.3983j}
MU3 = [mixing(2, 2, CHI * W[n])[3] for n in range(8)]          # (2,2,n) leakage into h32
MU4 = [mixing(2, 2, CHI * W[n])[4] for n in range(8)]          # (2,2,n) leakage into h42


def parse_label(q):
    return int(q[0]), int(q[1]), int(q[3])


def direct_values():
    """Direct Kerr couplings at chi* = 0.692085 (KY normalization: unit spherical (2,2) parent strains, mean lip).
    For the 00c0 product, the absolute errors in Z22 and Z32 are 1e-4 and 3e-5.
    For 00c1 the two near-horizon fills differ by 0.0011 in Z22."""
    return {"Z00c0": 0.3983270 + 0.0899917j, "Z32_00c0": 0.0509960 - 0.0177783j,
            "Z00c1": 0.0971754 + 0.0401040j, "Z32_00c1": 0.01586 - 0.00787j, "Z42_00c1": -0.000339 + 0.002315j}


def couplings(case="KY", direct=None):
    """Z22, Z32, Z42 per channel for case 'KY' or 'ratio'; `direct` (dict like direct_values()) overrides entries."""
    if case not in ("KY", "ratio"):
        raise KeyError(case)
    f = RATIO0 if case == "ratio" else {q: 1.0 for q in LABELS}
    Z = {q: dict(Z22=Z22_KY[q] * f[q], Z32=Z32_KY[q] * f[q], Z42=Z42_KY[q] * f[q], source=case) for q in LABELS}
    for name, val in (direct or {}).items():
        q = name[-4:]
        key = "Z32" if name.startswith("Z32_") else "Z42" if name.startswith("Z42_") else "Z22"
        Z[q][key] = val
        Z[q]["source"] = "direct(" + ",".join(sorted(set(Z[q]["source"].split(",")) | {key})) + ")"
    return Z


def channels(case="KY", a1="split", direct=None, labels=LABELS):
    """Per-channel template at t_ref = +3 M_i (KY frame)."""
    amp = {0: A0, 1: B_SPLIT_KY if a1 == "split" else BD}
    Z = couplings(case, direct)
    out = {}
    for q in labels:
        a, b, c = parse_label(q)
        nt = a + b + c + 1
        P = amp[a] * amp[b] * np.conj(amp[c])
        Om = W[a] + W[b] - np.conj(W[c])
        Dl = Om - W[nt]
        D = 1j * Dl
        C22, C32, C42 = Z[q]["Z22"] * P, Z[q]["Z32"] * P, Z[q]["Z42"] * P
        out[q] = dict(q=q, nt=nt, P=P, Omega=Om, Delta=Dl, D=D, d=abs(Dl) / -W[nt].imag,
                      Z22=Z[q]["Z22"], Z32=Z[q]["Z32"], Z42=Z[q]["Z42"], source=Z[q]["source"],
                      C22=C22, C32=C32, C42=C42, K=-D * C22, pQ3=Z[q]["Z32"] / Z[q]["Z22"],
                      mu3=MU3[nt], X32=C32 - MU3[nt] * C22, X42=C42 - MU4[nt] * C22)
    return out


def transport(ch, t0, key="K"):
    """Channel quantity (K, C22, C32, X32, ...) referenced at t0 [M_i after peak] instead of +3 M_i."""
    return ch[key] * np.exp(-1j * ch["Omega"] * (t0 - 3.0) / MF)


def reg_col(ch, tau):
    """(u_nt - v_Q)/D_Q, numerically stable for small D (tau in remnant units from the reference time)."""
    u = np.exp(-1j * W[ch["nt"]] * tau)
    return -u * np.expm1(-ch["D"] * tau) / ch["D"]


def joint_col(ch, tau):
    """(h22, h32) parts of the joint drive column; its coefficient is K referenced at tau = 0."""
    u = np.exp(-1j * W[ch["nt"]] * tau)
    v = np.exp(-1j * ch["Omega"] * tau)
    return reg_col(ch, tau), (ch["mu3"] * u - ch["pQ3"] * v) / ch["D"]


def outgoing(ch, tau3):
    """Predicted outgoing tones (h22, h32) of channel Q with tau3 = (t - 3 M_i)/M_f (no homogeneous part)."""
    v = np.exp(-1j * ch["Omega"] * tau3)
    return ch["C22"] * v, ch["C32"] * v


def family_drive(chs, tau3, nmax=4, joint=False):
    """Sum over channels with n_t <= nmax of K_Q R_Q (h22) [and the h32 part], all referenced at +3 M_i."""
    s22 = 0 * tau3 + 0j
    s32 = 0 * tau3 + 0j
    for ch in chs.values():
        if ch["nt"] <= nmax:
            one_overtone, crosscheck = joint_col(ch, tau3)
            s22 = s22 + ch["K"] * one_overtone
            s32 = s32 + ch["K"] * crosscheck
    return (s22, s32) if joint else s22


if __name__ == "__main__":
    import csv
    sys.stdout.reconfigure(encoding="utf-8")
    dv = direct_values()
    print("direct values found in mixed/benchmark records:", dv if dv else "none yet")
    fit7 = eight_tone_amplitudes(N=7)
    fit5 = eight_tone_amplitudes(N=5)
    rows = []
    for case in ("KY", "ratio"):
        for a1 in ("split", "dressed"):
            chs = channels(case, a1)
            print(f"\n=== couplings {case}, A_1 = {a1} B (KY frame, +3 M_i) ===")
            print(" Q    n_t  |P|      d       |Z22|    |K|(3M)   |K|(6M)   |K|(10M)  |K|/|K00c0,ratio|  "
                  "|C32|    pQ3              mu3_nt           |X32|(3M)")
            for q, ch in chs.items():
                k3, k6, k10 = (abs(transport(ch, t)) for t in (3, 6, 10))
                print(f" {q} {ch['nt']:3d}  {abs(ch['P']):7.4f} {ch['d']:7.4f} {abs(ch['Z22']):8.5f} {k3:9.3e} {k6:9.3e}"
                      f" {k10:9.3e}  {k3/2.62677e-3:8.3f}        {abs(ch['C32']):7.4f}  {ch['pQ3']:.4f}  {ch['mu3']:.4f}"
                      f"  {abs(ch['X32']):.4f}")
                ant = BD if ch["nt"] == 1 else None
                sh = {}
                for nm, amps in (("fit7", fit7), ("fit5", fit5)):
                    A = BD if ch["nt"] == 1 else amps[ch["nt"]]
                    sh[nm] = 1j * ch["K"] / A
                rows.append(dict(case=case, a1=a1, q=q, nt=ch["nt"], source=ch["source"],
                                 Omega_re=ch["Omega"].real, Omega_im=ch["Omega"].imag,
                                 Delta_re=ch["Delta"].real, Delta_im=ch["Delta"].imag, d=ch["d"],
                                 P_re=ch["P"].real, P_im=ch["P"].imag,
                                 Z22_re=ch["Z22"].real, Z22_im=ch["Z22"].imag, Z32_re=ch["Z32"].real,
                                 Z32_im=ch["Z32"].imag, C22_re=ch["C22"].real, C22_im=ch["C22"].imag,
                                 C32_re=ch["C32"].real, C32_im=ch["C32"].imag,
                                 K3_re=ch["K"].real, K3_im=ch["K"].imag, absK3=k3, absK6=k6, absK10=k10,
                                 pQ3_re=ch["pQ3"].real, pQ3_im=ch["pQ3"].imag, mu3_re=ch["mu3"].real,
                                 mu3_im=ch["mu3"].imag, X32_re=ch["X32"].real, X32_im=ch["X32"].imag,
                                 shift_fit7_re=sh["fit7"].real, shift_fit7_im=sh["fit7"].imag,
                                 shift_fit5_re=sh["fit5"].real, shift_fit5_im=sh["fit5"].imag))
    # checks
    ky = channels("KY")
    ra = channels("ratio")
    print("\nCHECK 00c0: K_ratio =", f"{ra['00c0']['K']:.8f}", "|K| =", f"{abs(ra['00c0']['K']):.5e}",
          "(calibration: 0.00065925-0.00254270i, 2.63e-3); K_KY =", f"{ky['00c0']['K']:.8f}", "(SM: 0.00041678-0.00137153i)")
    r6 = {}
    with open((_RELEASE_ROOT / 'nr_product_test/acquisition') / "data" / "physics_cubic_channels_0305.csv") as f:
        for r in csv.DictReader(f):
            r6[r["channel"]] = complex(float(r["K_KY_frame_re"]), float(r["K_KY_frame_im"]))
    print("CHECK vs acquisition physics_cubic_channels (KY, split B): max |K - K_frame| =",
          f"{max(abs(ky[q]['K'] - r6[q]) for q in LABELS):.2e}")
    print("fitted target amplitudes at +3 M_i (acquisition CCE, model a): N=7", np.round(abs(fit7[:5]), 3),
          " N=5", np.round(abs(fit5[:5]), 3))
    with open(WORK.parent / "data" / "family_template.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("written data/family_template.csv")
