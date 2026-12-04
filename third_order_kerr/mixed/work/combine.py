'Combine third.py outputs of the two lips: channels per lip and mean; optional helicity comparison (chi=0) or KY (chi>0).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys, json
import numpy as np

KEYS = ["UUU", "UUB", "UBU", "UBB", "BBU", "BBB"]
R29 = {"UUU": "UUU", "UUB": "UUB", "BBU": "BBU", "BBB": "BBB", "UBU": "UB+BU,U", "UBB": "UB+BU,B"}


def load(fn):
    d = json.load(open(fn))
    out = {}
    for k in KEYS:
        H = np.array(d["channels"][k])
        mult = 2 if k[0] != k[1] else 1
        out[k] = mult * (H[2, 0] + 1j * H[2, 1])
    out["EEE"] = sum(out[k] for k in KEYS)
    out["ruleA"] = out["BBU"] + out["UBU"]          # channels containing (B+, U-) = conj(q~0) q~0
    return out


def main():
    p, m = load(sys.argv[1]), load(sys.argv[2])
    mean = {k: (p[k] + m[k]) / 2 for k in p}
    ref = None
    if len(sys.argv) > 3:
        r = json.load(open("../../third_order_schwarzschild/helicity/data/chiral_%s.json" % sys.argv[3]))
        ref = {lip: {k: complex(*r[lip][R29[k]]["Hm"]) for k in KEYS} for lip in r}
        for lip in ref:
            ref[lip]["EEE"] = complex(*r[lip]["EEE"]["Hm"])
            ref[lip]["ruleA"] = ref[lip]["BBU"] + ref[lip]["UBU"]
    print("%-6s %-28s %-28s %-28s" % ("chan", "lip +88 (plus)", "lip -88 (minus)", "mean"))
    for k in KEYS + ["EEE", "ruleA"]:
        line = "%-6s %-28s %-28s %-28s" % (k, np.round(p[k], 9), np.round(m[k], 9), np.round(mean[k], 9))
        if ref:
            line += "  helicity mean %s |d| %.1e  minus|d| %.1e plus|d| %.1e" % (np.round(ref["mean"][k], 9), abs(mean[k] - ref["mean"][k]),
                     abs(m[k] - ref["minus"][k]), abs(p[k] - ref["plus"][k]))
        print(line)
    print("EEE - ruleA (KY-comparable) mean:", np.round(mean["EEE"] - mean["ruleA"], 9))


if __name__ == "__main__":
    main()
