'Collect second_order solve metadata and diagnostics into one table (data/SUMMARY.txt).'
import json
import glob
import os
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
REF_UU = 0.12337315592655552 - 0.0012221714932222078j
REF_UB = (0.016238930321990405 - 0.0015120035320036775j) / 2
lines = []
for jp in sorted(glob.glob(os.path.join(DATA, "X_*.json"))):
    tag = os.path.basename(jp)[2:-5]
    m = json.load(open(jp))
    if "lsres" not in m:
        continue
    d = {}
    dp = os.path.join(DATA, "diag_%s.json" % tag)
    if os.path.exists(dp):
        d = json.load(open(dp))
    s = "%-40s rank %5d/%5d  LS %s" % (tag, m.get("rank", -1), m.get("ncol", -1), " ".join("%.1e" % x for x in m["lsres"]))
    if "offgrid_res" in d:
        og = d["offgrid_res"]
        s += "  offgrid(S) %s" % " ".join("%.0e" % x for x in og["bulk_max"])
        if "bulk_max_terms" in og:
            s += "  offgrid(terms) %s" % " ".join("%.0e" % x for x in og["bulk_max_terms"])
    for k, v in d.items():
        if k.startswith("strain"):
            H = {nm: complex(*v[nm][4]) for nm in v}
            if abs(m["chi"] - 0.692085) < 1e-9:
                s += "  %s UU %.10f%+.10fi (d %.0e) UB %.10f%+.10fi (d %.0e) BB %.0e" % (
                    k, H["UU"].real, H["UU"].imag, abs(H["UU"] - REF_UU), H["UB"].real, H["UB"].imag,
                    abs(H["UB"] - REF_UB), abs(H["BB"]))
            else:
                s += "  %s UU %.10f%+.10fi UB %.10f%+.10fi BB %.0e" % (k, H["UU"].real, H["UU"].imag, H["UB"].real,
                                                                     H["UB"].imag, abs(H["BB"]))
    lines.append(s)
out = "\n".join(lines)
print(out)
open(os.path.join(DATA, "SUMMARY.txt"), "w").write(out + "\n")
