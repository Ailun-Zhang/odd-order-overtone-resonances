"""Spin table of Z00c0 (mean lip, KY normalization): full z, rule-A value (full - BBU - UB+BU,U) vs KY, Z32.
Usage: python -B spin_table.py   (uses the production files listed in FILES; missing spins are skipped)"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
import json
import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
KEYS = ["UUU", "UUB", "UBU", "UBB", "BBU", "BBB"]
KY = {}
KYSRC = {0.692085: "Table I"}
R29_CHI0 = 0.1349724 + 0.0172575j


def spin_files(chi):
    if chi == 0.0:
        return ("third_chi0.0000_n0_b-50_N40_th14_n6w_m0_n0_chi0.0000_b-50_N40_10_lip-88_u02_fillD.json",
                "thirdD_chi0.0000_b-50_N80_th14_chi0.0000_n00_bt-50_Nt60_Nl80_both.json")
    if abs(chi - 0.692085) < 1e-9:
        return ("third_chi0.6921_n0_b-50_N60_th20_n6w_m0_n0_chi0.6921_b-50_N64_14_lip-88_u02s_fillD.json",
                "thirdD_chi0.6921_b-50_N100_th20_chi0.6921_n00_bt-50_Nt60_Nl80_both_ascri.json")
    C = "%.4f" % chi
    if chi > 0.75:   # high spins: the highest m=0 resolution available (fill D, native Nt3=60/20), lip jump Nt3=100
        import glob, re
        cand = glob.glob(os.path.join(D, "third_chi%s_n0_b-50_N60_th20_n6w_m0_n0_chi%s_b-50_N*_*_lip-88_u02s_fillD.json" % (C, C)))
        if not cand:
            return ("missing", "missing")
        best = max(cand, key=lambda p: int(re.search(r"_b-50_N(\d+)_(\d+)_lip", os.path.basename(p)).group(1)))
        return (os.path.basename(best), "thirdD_chi%s_b-50_N100_th20_chi%s_n00_bt-50_Nt60_Nl80_scri_both_ascri.json" % (C, C))
    return ("third_chi%s_n0_b-50_N60_th20_n6w_m0_n0_chi%s_b-50_N40_14_lip-88_u02s_fillD.json" % (C, C),
            "thirdD_chi%s_b-50_N80_th20_chi%s_n00_bt-50_Nt60_Nl80_scri_both_ascri.json" % (C, C))


def load(fn, L):
    d = json.load(open(os.path.join(D, fn)))
    return {k: (2 if k[0] != k[1] else 1) * complex(*d["channels"][k][L]) for k in KEYS}


def zs(chi):
    nf, df = spin_files(chi)
    if not (os.path.exists(os.path.join(D, nf)) and os.path.exists(os.path.join(D, df))):
        return None
    out = {}
    for L in (2, 3):
        n, d = load(nf, L), load(df, L)
        mean = {k: n[k] + d[k] / 2 for k in KEYS}
        out[L] = dict(full=sum(mean.values()), ruleA=mean["BBU"] + mean["UBU"], jump=sum(d.values()), ch=mean)
    return out


def f(z):
    return "%.6f%+.6fi" % (z.real, z.imag)


def main():
    print("%-9s %-24s %-24s %-24s %-9s %-24s" % ("chi", "Z22 full", "Z22 - ruleA", "KY", "rel diff", "Z32 full"))
    for chi in (0.0, 0.1, 0.3, 0.5, 0.692085, 0.8, 0.9, 0.95):
        r = zs(chi)
        if r is None:
            continue
        a = r[2]["full"] - r[2]["ruleA"]
        ky = KY.get(chi)
        if ky is None:
            print("%-9g %-24s %-24s %-24s %-9s %-24s  arg(Z22) %.2f deg  BBB %.1e" % (chi, f(r[2]["full"]), f(a), "-", "-", f(r[3]["full"]),
                  np.degrees(np.angle(r[2]["full"])), abs(r[2]["ch"]["BBB"])))
            continue
        print("%-9g %-24s %-24s %-24s %-9.1e %-24s  |Z22|/|KY| %.3f  arg(Z22) %.2f deg  BBB %.1e" % (
            chi, f(r[2]["full"]), f(a), f(ky) + (" (" + KYSRC[chi] + ")" if chi in KYSRC else ""), abs(a / ky - 1),
            f(r[3]["full"]), abs(r[2]["full"]) / abs(ky), np.degrees(np.angle(r[2]["full"])), abs(r[2]["ch"]["BBB"])))
    print("chi=0 reference (helicity EEE): %s" % f(R29_CHI0))


if __name__ == "__main__":
    main()
