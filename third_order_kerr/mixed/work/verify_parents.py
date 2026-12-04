"""(1) Which parents did each step use?  Every step takes the parent mode from metric2d.get_mode(chi) and stores the
frequency it derived from it: w1d / lipmodes W = w - conj(w) (m=0), m=4 field W = 2w, m=0 field W = w - conj(w),
cubic W3 = 2w - conj(w).  Compare with the parents file of that spin and with chi*.
(2) Complex-distance error budget at chi* from the stored files.
Usage: python -B verify_parents.py"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
import glob
import json
import numpy as np
import post_block as PB

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
KEYS = PB.KEYS


def wpar(chi):
    fn = "parents_chi0692.json" if abs(chi - 0.692085) < 1e-9 else "parents_chi%.4f.json" % chi
    return complex(*json.load(open(os.path.join(D, fn)))["0"]["w"])


def part1():
    wstar = wpar(0.692085)
    print("step-by-step parent frequency check (|stored - expected(this spin)|, |stored - expected(chi*)|)")
    for chi in (0.3, 0.5, 0.692085, 0.8, 0.9, 0.95):
        C = "%.4f" % chi
        w = wpar(chi)
        exp = {"m0": w - np.conj(w), "m4": 2 * w, "W3": 2 * w - np.conj(w)}
        exps = {"m0": wstar - np.conj(wstar), "m4": 2 * wstar, "W3": 2 * wstar - np.conj(wstar)}
        rows = []
        for f in sorted(glob.glob(os.path.join(D, "w1d_chi%s_*scri.npz" % C))):
            rows.append(("weyl1d " + os.path.basename(f)[4:40], complex(np.load(f)["W"]), "m0"))
        for f in sorted(glob.glob(os.path.join(D, "lipmodes_chi%s_*scri_N*.npz" % C))):
            rows.append(("lipdiff " + os.path.basename(f)[9:60], complex(np.load(f)["W"]), "m0"))
        for f in sorted(glob.glob(os.path.join(D, "X_n6_m4_n0_chi%s_*.json" % C))):
            rows.append(("m=4 2D " + os.path.basename(f)[2:45], complex(*json.load(open(f))["W"]), "m4"))
        for f in sorted(glob.glob(os.path.join(D, "X_n6w_m0_n0_chi%s_*.json" % C))):
            rows.append(("m=0 2D " + os.path.basename(f)[2:60], complex(*json.load(open(f))["W"]), "m0"))
        for f in sorted(glob.glob(os.path.join(D, "third_chi%s_*.json" % C))):
            if f.endswith("_assembled.json"):
                continue
            d = json.load(open(f))
            if "W3" in d:
                rows.append(("cubic " + os.path.basename(f)[6:95], complex(*d["W3"]), "W3"))
        if not rows:
            continue
        print("chi = %g: parents file w220 = %.10f%+.10fi (chi*: %.10f%+.10fi)" % (chi, w.real, w.imag, wstar.real, wstar.imag))
        for name, W, k in rows:
            print("   %-95s %.1e  %.1e" % (name, abs(W - exp[k]), abs(W - exps[k])))


def chan(fn, L=2):
    d = json.load(open(os.path.join(D, fn)))
    return {k: (2 if k[0] != k[1] else 1) * complex(*d["channels"][k][L]) for k in KEYS}


def mean(nat, dl):
    n, d = chan(nat), chan(dl)
    m = {k: n[k] + d[k] / 2 for k in KEYS}
    return m, sum(m.values()), m["BBU"] + m["UBU"]


def part2():
    s = "third_chi0.6921_n0_b-50_N60_th20_n6w_m0_n0_chi0.6921_b-50_N%d_14_lip-88_u02s_%s.json"
    j = "thirdD_chi0.6921_b-50_N%d_th20_chi0.6921_n00_bt-50_Nt60_Nl80_both_ascri.json"
    KY = 0.233595 + 0.065330j
    m64, z64, a64 = mean(s % (64, "fillD"), j % 100)
    m40, z40, a40 = mean(s % (40, "fillD"), j % 80)
    m64E, z64E, a64E = mean(s % (64, "fillE"), j % 100)
    m64j, z64j, a64j = mean(s % (64, "fillD"), j % 80)
    print("\nchi* complex distances (Z22, mean lip):")
    print("  production Nt=64 fill D jump100: Z22 %.7f%+.7fi" % (z64.real, z64.imag))
    print("  Nt 40 -> 64 (fill D):            |dZ22| %.2e ; rule-A part %.2e (BBU %.1e, UB+BU,U %.1e) ; non-rule-A part %.2e"
          % (abs(z64 - z40), abs(a64 - a40), abs(m64["BBU"] - m40["BBU"]), abs(m64["UBU"] - m40["UBU"]), abs((z64 - a64) - (z40 - a40))))
    print("  non-rule-A part vs KY Table I:   Nt=40 %.2e ; Nt=64 %.2e" % (abs(z40 - a40 - KY), abs(z64 - a64 - KY)))
    print("  fill D vs E at Nt=64:            |dZ22| %.2e ; rule-A part %.2e ; non-rule-A part %.2e"
          % (abs(z64 - z64E), abs(a64 - a64E), abs((z64 - a64) - (z64E - a64E))))
    print("  lip jump Nt3 80 -> 100:          |dZ22| %.2e ; rule-A part %.2e" % (abs(z64 - z64j), abs(a64 - a64j)))


if __name__ == "__main__":
    part1()
    part2()
