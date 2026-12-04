'Compare third.py channel output (H- (2,2)) with helicity chiral_00c0/00c1 lips. Usage: python -B compare_helicities.py file.json product'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys, json
import numpy as np

def main():
    d = json.load(open(sys.argv[1])); prod = sys.argv[2]
    r = json.load(open("../../third_order_schwarzschild/helicity/data/chiral_%s.json" % prod))
    mine = {}
    for k, v in d["channels"].items():
        H = np.array(v); mine[k] = H[2, 0] + 1j * H[2, 1]
    m = {"UUU": mine["UUU"], "UUB": mine["UUB"], "BBU": mine["BBU"], "BBB": mine["BBB"],
         "UB+BU,U": 2 * mine["UBU"], "UB+BU,B": 2 * mine["UBB"]}
    m["EEE"] = sum(m.values())
    for lip in r:
        print("--- helicity lip:", lip)
        for k, v in m.items():
            ref = r[lip][k]["Hm"]; ref = ref[0] + 1j * ref[1]
            print("  %-8s mine %s  helicity %s  |diff| %.2e" % (k, np.round(v, 9), np.round(ref, 9), abs(v - ref)))

if __name__ == "__main__":
    main()
