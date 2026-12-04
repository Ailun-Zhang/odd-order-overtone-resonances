'Post block.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import json
import numpy as np

KEYS = ["UUU", "UUB", "UBU", "UBB", "BBU", "BBB"]
LAB = {"UUU": "UUU", "UUB": "UUB", "UBU": "UB+BU,U", "UBB": "UB+BU,B", "BBU": "BBU", "BBB": "BBB"}
KY = {0.692085: {2: 0.233595 + 0.065330j, 3: 0.051180 + 0.011079j, 4: 0.005156 + 0.002817j},
      0.5: {2: 0.168437591 + 0.030620380j}, 0.3: {2: 0.120984305 + 0.017409905j}, 0.1: {2: 0.086709794 + 0.013163790j},
      0.0: {2: 0.073204018 + 0.012452815j}, 0.8: {2: 0.29072867089285 + 0.11140448793447j}}


def load(fn, L):
    d = json.load(open(fn))
    return {k: (2 if k[0] != k[1] else 1) * complex(*d["channels"][k][L]) for k in KEYS}


def fmt(z):
    return "%.7f%+.7fi" % (z.real, z.imag)


def main():
    nat_fn, dlt_fn, chi = sys.argv[1], sys.argv[2], float(sys.argv[3])
    lines = []
    for L in (2, 3):
        nat, dlt = load(nat_fn, L), load(dlt_fn, L)
        mean = {k: nat[k] + dlt[k] / 2 for k in KEYS}
        full = sum(mean.values())
        ruleA = mean["BBU"] + mean["UBU"]
        ky = KY.get(round(chi, 6), {}).get(L)
        lines.append(" L=%d (Z%d2), mean lip: full %s ; minus-lip %s ; lip jump %s" % (L, L, fmt(full), fmt(sum(nat.values())), fmt(sum(dlt.values()))))
        lines.append("   channels: " + ", ".join("%s %s" % (LAB[k], fmt(mean[k])) for k in KEYS))
        line = "   rule-A channels (BBU + UB+BU,U) %s ; full - ruleA %s" % (fmt(ruleA), fmt(full - ruleA))
        if ky is not None:
            line += " ; KY %s -> (full-ruleA) - KY = %s (|.| %.1e, rel %.1e) ; full/KY = %s" % (
                fmt(ky), fmt(full - ruleA - ky), abs(full - ruleA - ky), abs((full - ruleA) / ky - 1), fmt(full / ky))
        lines.append(line)
    z2 = sum(load(nat_fn, 2)[k] + load(dlt_fn, 2)[k] / 2 for k in KEYS)
    z3 = sum(load(nat_fn, 3)[k] + load(dlt_fn, 3)[k] / 2 for k in KEYS)
    lines.append(" Z32/Z22 = %s" % fmt(z3 / z2))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
