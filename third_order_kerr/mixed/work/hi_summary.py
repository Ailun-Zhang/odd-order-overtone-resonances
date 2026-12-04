"""Convergence summary of Z00c0 at one spin from any number of data directories (local data/ and returned cluster cases).
Collects every native cubic third_chi<C>_n0_b-50_N<Nt3>_th<nth3>_n6w_m0_n0_chi<C>_b-50_N<Nt>_<Nth>_lip-88_u02s_<variant>.json
(variant fillD, fillE, fillD_m4B) and the lip jump thirdD_chi<C>_b-50_N<n>_th20_<w1dtag>_both_ascri.json (largest n; any
w1d tag, the one of the same directory preferred). All differences are complex distances.
Usage: python -B hi_summary.py chi [dir1 dir2 ...]   (default dir: ../data)"""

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

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = PB.KEYS
KY = {}
BT = os.environ.get("MIXED_BETA", "-50")   # contour angle tag of the files (b<BT>), default -50
PAT = re.compile(r"third_chi[0-9.]+_n0_b%s_N(\d+)_th(\d+)_n6w_m0_n0_chi[0-9.]+_b%s_N(\d+)_(\d+)_lip-88_(u\d+s)_(fill[DE](?:_m4B)?)\.json$" % (BT, BT))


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


def jumps_in(dirs, C):
    out = {}
    for dd in dirs:
        for p in glob.glob(os.path.join(dd, "thirdD_chi%s_b%s_N*_th20_*_both_ascri.json" % (C, BT))):
            n = int(re.search(r"_b%s_N(\d+)_th20_" % BT, os.path.basename(p)).group(1))
            out.setdefault(dd, {})[n] = p
    return out


def f(z):
    return "%.7f%+.7fi" % (z.real, z.imag)


def main():
    chi = float(sys.argv[1])
    dirs = sys.argv[2:] or [os.path.join(HERE, "..", "data")]
    C = "%.4f" % chi
    J = jumps_in(dirs, C)
    if not J:
        print("no lip jump file"); return
    runs, jsrc = {}, {}
    for dd in dirs:
        jd = J.get(dd) or next(iter(J.values()))
        jbest = jd[max(jd)]
        lmx = 8
        wf = glob.glob(os.path.join(dd, "w1d_chi%s_n00_bt%s_*_scri.npz" % (C, BT)))
        if wf:
            lmx = int(np.load(wf[0])["lmax"])
        for p in glob.glob(os.path.join(dd, "third_chi%s_n0_b%s_N*_n6w_m0_n0_chi%s_*.json" % (C, BT, C))):
            mm = PAT.search(os.path.basename(p))
            if not mm:
                continue
            m4 = re.search(r"_N(\d+_\d+)_u02$", json.load(open(p)).get("tag4", ""))
            m4 = m4.group(1) if m4 else "?"
            if mm.group(5) != "u02s":
                m4 = m4 + "/" + mm.group(5)
            if lmx != 8:
                m4 = m4 + "/l%d" % lmx
            if mm.group(6).endswith("_m4B"):
                m4 = m4 + "(B)"
            key = (int(mm.group(3)), int(mm.group(4)), mm.group(6).replace("_m4B", ""), int(mm.group(1)), int(mm.group(2)), m4)
            runs[key] = assemble(p, jbest)
            jsrc[key] = (jd, p)
    ky = KY.get(round(chi, 6))
    print("chi = %g ; %d variants (m=0 Nt x Nth, variant, native Nt3/nth3; lip jump = largest Nt3 of the same directory):" % (chi, len(runs)))
    for key in sorted(runs):
        r = runs[key]
        a = r[2]["full"] - r[2]["ruleA"]
        line = "  %3dx%-2d m4 %-8s %-6s %d/%d  Z22 %s  Z32 %s  full-ruleA %s  BBB %.1e" % (key[0], key[1], key[5], key[2], key[3], key[4], f(r[2]["full"]),
                                                                              f(r[3]["full"]), f(a), abs(r[2]["ch"]["BBB"]))
        if ky is not None:
            line += "  |.-KY| %.1e" % abs(a - ky)
        print(line)
    print("fill D-E per resolution (|dZ22|; channels UUB, UB+BU,U, BBU, UUU):")
    for (Nt, Nth, v, N3, th3, m4) in sorted(runs):
        if v == "fillD" and (Nt, Nth, "fillE", N3, th3, m4) in runs:
            d, e = runs[(Nt, Nth, "fillD", N3, th3, m4)][2], runs[(Nt, Nth, "fillE", N3, th3, m4)][2]
            print("  %3dx%-2d m4 %-8s %.2e   UUB %.1e  UBU %.1e  BBU %.1e  UUU %.1e   rule-A value D-E %.1e" % (
                Nt, Nth, m4, abs(d["full"] - e["full"]), abs(d["ch"]["UUB"] - e["ch"]["UUB"]), abs(d["ch"]["UBU"] - e["ch"]["UBU"]),
                abs(d["ch"]["BBU"] - e["ch"]["BBU"]), abs(d["ch"]["UUU"] - e["ch"]["UUU"]),
                abs((d["full"] - d["ruleA"]) - (e["full"] - e["ruleA"]))))
    for Nth0, m40 in sorted(set((k[1], k[5]) for k in runs)):
        Ds = sorted(k for k in runs if k[2] == "fillD" and k[3] == 60 and k[1] == Nth0 and k[5] == m40)
        if len(Ds) > 1:
            print("fill D, successive m=0 resolutions at Nth=%d, m4 %s (|dZ22|, rule-A value, ratio of successive shifts):" % (Nth0, m40))
            prev = None
            for k0, k1 in zip(Ds, Ds[1:]):
                dz = abs(runs[k1][2]["full"] - runs[k0][2]["full"])
                da = abs((runs[k1][2]["full"] - runs[k1][2]["ruleA"]) - (runs[k0][2]["full"] - runs[k0][2]["ruleA"]))
                print("  %dx%d -> %dx%d  %.2e   rule-A value %.2e%s" % (k0[0], k0[1], k1[0], k1[1], dz, da, "" if prev is None else "   ratio %.1f" % (prev / dz)))
                prev = dz
    for k in sorted(runs):
        if k[2] != "fillD":
            continue
        if k[3] != 60:
            base = (k[0], k[1], "fillD", 60, 20, k[5])
            if base in runs:
                print("native Nt3/nth3 %d/%d at %dx%d (m4 %s): |dZ22| %.2e" % (k[3], k[4], k[0], k[1], k[5], abs(runs[k][2]["full"] - runs[base][2]["full"])))
        elif k[5].endswith("(B)"):
            base = (k[0], k[1], "fillD", 60, 20, k[5][:-3])
            if base in runs:
                kE, bE = (k[0], k[1], "fillE", 60, 20, k[5]), (k[0], k[1], "fillE", 60, 20, k[5][:-3])
                extra = "" if kE not in runs or bE not in runs else ", fill E %.2e" % abs(runs[kE][2]["full"] - runs[bE][2]["full"])
                print("m4 check at %dx%d: m4 %s -> %s |dZ22| fill D %.2e%s" % (k[0], k[1], k[5][:-3], k[5], abs(runs[k][2]["full"] - runs[base][2]["full"]), extra))
    grp = {}
    for k in runs:
        if k[2] == "fillD" and k[3] == 60:
            grp.setdefault((k[0], k[5]), []).append(k[1])
    for (Nt, m4), ths in sorted(grp.items()):
        if len(ths) > 1:
            ths = sorted(ths)
            a, b = runs[(Nt, ths[0], "fillD", 60, 20, m4)][2], runs[(Nt, ths[-1], "fillD", 60, 20, m4)][2]
            print("angular check at Nt=%d (m4 %s): Nth %d -> %d |dZ22| %.2e" % (Nt, m4, ths[0], ths[-1], abs(b["full"] - a["full"])))
    m4s = {}
    for k in runs:
        if k[2] == "fillD" and k[3] == 60 and not k[5].endswith("(B)"):
            m4s.setdefault((k[0], k[1]), []).append(k[5])
    for (Nt, Nth), ms in sorted(m4s.items()):
        if len(ms) > 1:
            ms = sorted(ms)
            for mA, mB in zip(ms, ms[1:]):
                print("m4 resolution at %dx%d: %s vs %s |dZ22| fill D %.2e" % (Nt, Nth, mA, mB, abs(runs[(Nt, Nth, "fillD", 60, 20, mB)][2]["full"] - runs[(Nt, Nth, "fillD", 60, 20, mA)][2]["full"])))
    top = max((k for k in runs if k[2] == "fillD" and k[3] == 60), default=None)
    if top is not None:
        jd, nat = jsrc[top]
        if len(jd) >= 2:
            ns = sorted(jd)
            a1, a2 = assemble(nat, jd[ns[-2]]), assemble(nat, jd[ns[-1]])
            print("lip jump Nt3 %d -> %d at %dx%d: %.2e ; jump itself %s (%.2f%% of |Z22|)" % (ns[-2], ns[-1], top[0], top[1],
                  abs(a2[2]["full"] - a1[2]["full"]), f(a2[2]["jump"]), 100 * abs(a2[2]["jump"]) / abs(a2[2]["full"])))


if __name__ == "__main__":
    main()
