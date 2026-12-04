'Tabulate cubic results (data/z3_*.json): z22, z32, z42 for the production fill and the spread over the listed\nvariants; compare with the chi=0 reference (helicity/one_overtone/KY) or KY Table I at chi*.'
import sys
import json
import glob
import numpy as np
import metric2d as MD

KY = {0.0: dict(z22=0.0340058715 + 0.0106717167j),
      0.692085: dict(z22=0.096999 + 0.039882j, z32=0.015839 - 0.007880j, z42=-0.000341 + 0.002315j)}
MULT = dict(UUU=1, UUB=1, UBU=2, UBB=2, BBU=1, BBB=1)
flt = sys.argv[1] if len(sys.argv) > 1 else ""
for fn in sorted(glob.glob(str(MD.DATA / "z3_*.json"))):
    if flt not in fn:
        continue
    d = json.load(open(fn))
    fills = list(d["fills"].keys())
    def zL(f, key):
        H = d["fills"][f].get(key)
        if H is None:
            return np.nan
        return sum(MULT[n] * complex(*H[n]) for n in MULT)
    f0 = fills[0]
    z22 = complex(*d["fills"][f0]["z"])
    z32, z42 = zL(f0, "H32"), zL(f0, "H42")
    spread = max(abs(complex(*d["fills"][f]["z"]) - z22) for f in fills[1:5]) if len(fills) > 1 else 0.0
    ref = KY.get(d["chi"], {})
    line = "%s\n   chi=%g beta=%g N=%d nth=%d fill %s: z22 = %.8f%+.8fi (spread %.1e)" % (
        fn.split("z3_")[-1][:110], d["chi"], d["beta"], d["N"], d["nth"], f0, z22.real, z22.imag, spread)
    if "z22" in ref:
        line += "  |z22-ref| %.2e (rel %.1e)" % (abs(z22 - ref["z22"]), abs(z22 - ref["z22"]) / abs(ref["z22"]))
    if not np.isnan(z32):
        line += "\n   z32 = %.7f%+.7fi" % (z32.real, z32.imag)
        if "z32" in ref:
            line += " (KY %.6f%+.6fi, |d| %.1e)" % (ref["z32"].real, ref["z32"].imag, abs(z32 - ref["z32"]))
    if not np.isnan(z42):
        line += "  z42 = %.7f%+.7fi" % (z42.real, z42.imag)
        if "z42" in ref:
            line += " (KY %.6f%+.6fi, |d| %.1e)" % (ref["z42"].real, ref["z42"].imag, abs(z42 - ref["z42"]))
    print(line)
