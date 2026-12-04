"""Convergence summary of Z00c0 at a spin: every m=0 resolution found (third_*_N<Nt>_<Nth>_lip-88_u02s_fill[DE].json),
native Nt3/nth3 60/20 (and 80/24 if present), lip jump Nt3 = 100 if present else 80.  All differences are complex distances.
Usage: python -B hi_summary.py chi"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
import re
import sys
import glob
import json
import numpy as np
import post_block as PB

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
KEYS = PB.KEYS
KY = {}


def load(fn, L):
    d = json.load(open(fn))
    return {k: (2 if k[0] != k[1] else 1) * complex(*d["channels"][k][L]) for k in KEYS}


def assemble(nat, jump):
    out = {}
    for L in (2, 3):
        n, d = load(nat, L), load(jump, L)
        m = {k: n[k] + d[k] / 2 for k in KEYS}
        out[L] = dict(full=sum(m.values()), ruleA=m["BBU"] + m["UBU"], ch=m, jump=sum(d.values()))
    return out


def f(z):
    return "%.7f%+.7fi" % (z.real, z.imag)


def main():
    chi = float(sys.argv[1])
    C = "%.4f" % chi
    jumps = {n: os.path.join(D, "thirdD_chi%s_b-50_N%d_th20_chi%s_n00_bt-50_Nt60_Nl80_scri_both_ascri.json" % (C, n, C)) for n in (80, 100)}
    jumps = {n: p for n, p in jumps.items() if os.path.exists(p)}
    if not jumps:
        print("no lip jump file"); return
    jbest = jumps[max(jumps)]
    pat = os.path.join(D, "third_chi%s_n0_b-50_N*_th*_n6w_m0_n0_chi%s_b-50_N*_*_lip-88_u02s_fill*.json" % (C, C))
    runs = {}
    for p in glob.glob(pat):
        mm = re.search(r"_N(\d+)_th(\d+)_n6w_m0_n0_chi[0-9.]+_b-50_N(\d+)_(\d+)_lip-88_u02s_fill(\w)\.json$", os.path.basename(p))
        if mm:
            N3, th3, Nt, Nth, fill = int(mm.group(1)), int(mm.group(2)), int(mm.group(3)), int(mm.group(4)), mm.group(5)
            runs[(Nt, Nth, fill, N3, th3)] = assemble(p, jbest)
    ky = KY.get(round(chi, 6))
    print("chi = %g ; lip jump Nt3 = %d ; variants (m=0 Nt x Nth, fill, native Nt3/nth3):" % (chi, max(jumps)))
    for key in sorted(runs):
        r = runs[key]
        a = r[2]["full"] - r[2]["ruleA"]
        line = "  %2dx%-2d fill %s %d/%d  Z22 %s  Z32 %s  ruleA %s  full-ruleA %s" % (key[0], key[1], key[2], key[3], key[4], f(r[2]["full"]),
                                                                                f(r[3]["full"]), f(r[2]["ruleA"]), f(a))
        if ky is not None:
            line += "  |.-KY| %.1e" % abs(a - ky)
        print(line)
    print("fill D-E per resolution (|dZ22|; U+ x m=0 channels UUB, UB+BU,U):")
    for (Nt, Nth, fill, N3, th3) in sorted(runs):
        if fill == "D" and (Nt, Nth, "E", N3, th3) in runs:
            d, e = runs[(Nt, Nth, "D", N3, th3)][2], runs[(Nt, Nth, "E", N3, th3)][2]
            print("  %2dx%-2d  %.2e   UUB %.1e  UBU %.1e  BBU %.1e  UUU %.1e" % (Nt, Nth, abs(d["full"] - e["full"]), abs(d["ch"]["UUB"] - e["ch"]["UUB"]),
                                                                       abs(d["ch"]["UBU"] - e["ch"]["UBU"]), abs(d["ch"]["BBU"] - e["ch"]["BBU"]), abs(d["ch"]["UUU"] - e["ch"]["UUU"])))
    Ds = sorted(k for k in runs if k[2] == "D" and k[3] == 60)
    print("fill D, successive m=0 resolutions (|dZ22|, rule-A part):")
    for k0, k1 in zip(Ds, Ds[1:]):
        r0, r1 = runs[k0][2], runs[k1][2]
        print("  %dx%d -> %dx%d  %.2e   ruleA %.2e" % (k0[0], k0[1], k1[0], k1[1], abs(r1["full"] - r0["full"]), abs(r1["ruleA"] - r0["ruleA"])))
    for k in runs:
        if k[3] != 60 and (k[0], k[1], k[2], 60, 20) in runs:
            print("native Nt3/nth3 60/20 -> %d/%d at %dx%d fill %s: %.2e" % (k[3], k[4], k[0], k[1], k[2], abs(runs[k][2]["full"] - runs[(k[0], k[1], k[2], 60, 20)][2]["full"])))
    if len(jumps) == 2 and Ds:
        nat = [p for p in glob.glob(pat) if "_N%d_%d_lip" % (Ds[-1][0], Ds[-1][1]) in p and "_N60_th20_" in p and p.endswith("fillD.json")][0]
        a80, a100 = assemble(nat, jumps[80]), assemble(nat, jumps[100])
        print("lip jump Nt3 80 -> 100: %.2e ; jump itself %s (%.2f%% of |Z22|)" % (abs(a100[2]["full"] - a80[2]["full"]), f(a100[2]["jump"]),
                                                                              100 * abs(a100[2]["jump"]) / abs(a100[2]["full"])))


if __name__ == "__main__":
    main()
