"populations S6e: threshold table on the redshifted-mass grid (data/s6a_M*.csv): medians over 12 sky draws of the actual rho_RD\nand the face-on-equivalent rho_RD (our convention), and the face-on equivalent in Bhagwat+22's convention: as implemented\n(divide by c(M)) and as quoted by them (divide by 1.88 c(M); their 1e6 Msun / 2 Gpc example), for a = whole (6,6) at SNR 5,\nc3 = Z66 at 3 sigma with the quadratic part fixed, q3 = quadratic part free; iota = 45 / 60 / 75 / 90 deg."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
from pathlib import Path
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parents[1] / "data"
lines = ["populations S6a thresholds (medians over sky) for the (6,6) harmonic of an SXS:BBH:0305-like merger, exact LISA A/E response.",
         "Per M_z: actual rho_RD at iota = 45/60/75/90 deg | face-on equivalent (ours) | face-on equivalent in Bhagwat+22's",
         "convention as quoted (ours / (1.88 c)), c = bridge ours/Bhagwat-as-implemented (unreliable above ~2e7 Msun: leakage)."]
files = sorted(D.glob("s6a_M*.csv"), key=lambda p: float(list(csv.DictReader(open(p)))[0]["mass"]))
for p in files:
    rows = list(csv.DictReader(open(p)))
    M = float(rows[0]["mass"]); c = float(rows[0]["c_bridge"])
    for k, lab in (("a", "a  h66 SNR 5"), ("c3", "c3 Z66 3sig"), ("q3", "q3 quad free")):
        act, fo = [], []
        for inc in (45, 60, 75, 90):
            sel = [r for r in rows if float(r["inc"]) == inc]
            act.append(np.median([float(r["thr_" + k]) for r in sel]))
            fo.append(np.median([float(r["thr_" + k]) / float(r["rho_fo_ratio"]) for r in sel]))
        lines.append(f" M_z {M:8.1e} (c {c:5.2f}) {lab:13s}: actual " + "/".join(f"{x:.0f}" for x in act) +
                     " | face-on-eq " + "/".join(f"{x:.0f}" for x in fo) +
                     " | Bhagwat-quoted " + "/".join(f"{x/(1.88*c):.0f}" for x in fo))
txt = "\n".join(lines)
(D / "s6_threshold_table.txt").write_text(txt + "\n", encoding="utf-8")
print(txt)
