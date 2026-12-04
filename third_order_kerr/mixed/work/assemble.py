"Final assembly of z(I0 I0 conj I0): native-lip channels (third.py json) + analytic lip difference (third_delta.py json).\nChannels per helicity labels; z_minus (native, beta=-88 side = helicity 'minus'), z_plus = z_minus + z_D, z_mean = z_minus + z_D/2.\nRule A (KY convention): KY = full - (BBU + UB+BU,U), the channels containing conj(q~0) q~0."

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
KY = {0.692085: dict(z00c0=0.233595 + 0.065330j, z00c1=0.096999 + 0.039882j)}


def load(fn):
    d = json.load(open(fn))
    out = {}
    for k in KEYS:
        H = np.array(d["channels"][k])
        out[k] = (2 if k[0] != k[1] else 1) * (H[2, 0] + 1j * H[2, 1])
    return out


def main():
    nat, dlt, chi = load(sys.argv[1]), load(sys.argv[2]), float(sys.argv[3])
    res = {}
    for k in KEYS:
        res[k] = dict(minus=nat[k], D=dlt[k], plus=nat[k] + dlt[k], mean=nat[k] + dlt[k] / 2)
    tot = {p: sum(res[k][p] for k in KEYS) for p in ("minus", "D", "plus", "mean")}
    ruleA = {p: res["BBU"][p] + res["UBU"][p] for p in ("minus", "D", "plus", "mean")}
    helicity = None
    if len(sys.argv) > 4:
        r = json.load(open("../../third_order_schwarzschild/helicity/data/chiral_%s.json" % sys.argv[4]))
        helicity = {lip: {k: complex(*r[lip][LAB[k]]["Hm"]) for k in KEYS} for lip in r}
        for lip in helicity:
            helicity[lip]["EEE"] = complex(*r[lip]["EEE"]["Hm"])
    print("chi = %g   (2,2) H- channel strains, unit spherical parents, KY normalization" % chi)
    print("%-9s %-26s %-26s %-26s" % ("channel", "minus (native)", "lip jump D", "mean"))
    for k in KEYS:
        line = "%-9s %-26s %-26s %-26s" % (LAB[k], np.round(res[k]["minus"], 7), np.round(res[k]["D"], 7), np.round(res[k]["mean"], 7))
        if helicity:
            line += "  helicity mean %s |d| %.1e" % (np.round(helicity["mean"][k], 7), abs(res[k]["mean"] - helicity["mean"][k]))
        print(line)
    line = "%-9s %-26s %-26s %-26s" % ("EEE", np.round(tot["minus"], 7), np.round(tot["D"], 7), np.round(tot["mean"], 7))
    if helicity:
        line += "  helicity mean %s |d| %.1e" % (np.round(helicity["mean"]["EEE"], 7), abs(tot["mean"] - helicity["mean"]["EEE"]))
    print(line)
    print("rule-A channels (BBU + UB+BU,U), mean: %s ; full - ruleA (KY-comparable): %s" % (np.round(ruleA["mean"], 7), np.round(tot["mean"] - ruleA["mean"], 7)))
    ky = KY.get(round(chi, 6))
    if ky:
        z = tot["mean"]; zA = tot["mean"] - ruleA["mean"]
        print("KY Table I 00c0 %s :  full/KY - 1 = %s  (|.| %.3f);  (full - ruleA)/KY - 1 = %s (|.| %.2e)" % (
            ky["z00c0"], np.round(z / ky["z00c0"] - 1, 5), abs(z / ky["z00c0"] - 1), np.round(zA / ky["z00c0"] - 1, 5), abs(zA / ky["z00c0"] - 1)))
    out = dict(chi=chi, channels={LAB[k]: {p: [v.real, v.imag] for p, v in res[k].items()} for k in KEYS},
               EEE={p: [v.real, v.imag] for p, v in tot.items()}, ruleA={p: [v.real, v.imag] for p, v in ruleA.items()},
               sources=[sys.argv[1], sys.argv[2]])
    json.dump(out, open(sys.argv[1].replace(".json", "_assembled.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
