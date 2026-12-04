'offset: category hypotheses KY = ours + sum_K (alpha_K - 1) part_K over D, P, O, N (and on-axis L parts).'
import csv, itertools, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hypotheses import load, ky, fit, DISCREPANT

CAT = {"00c0": {"D": "direct", "P": "00", "O": "0c0"},
       "01c0": {"D": "direct", "P": "01", "O": "0c0", "N": "1c0"},
       "01c1": {"D": "direct", "P": "01", "O": "1c1", "N": "0c1"},
       "11c1": {"D": "direct", "P": "11", "O": "1c1"}}

def part(parts, c, key):
    if key in ("D", "P", "O", "N"):
        name = CAT[c].get(key)
        if name is None:
            return 0j, 0j
        z, b = parts[name]
        return z, np.sqrt(6)*b
    if key.startswith("O:"):              # on-axis multipole subset, e.g. O:01
        name = CAT[c]["O"]
        z = sum(parts[f"{name}:{l}"][0] for l in map(int, key[2:]))
        b = sum(parts[f"{name}:{l}"][1] for l in map(int, key[2:]))
        return z, np.sqrt(6)*b
    raise KeyError(key)

data = {c: load(c) for c in DISCREPANT}
delta = [ky(c)-data[c][0] for c in DISCREPANT]
scale = [abs(ky(c)) for c in DISCREPANT]
keys = ["D", "P", "O", "N", "O:01", "O:234", "O:0", "O:1", "O:2"]
out = []
for n in (1, 2, 3):
    for combo in itertools.combinations(keys, n):
        cats = [k[0] for k in combo]
        if "O" in cats and any(k.startswith("O:") for k in combo) and combo.count("O") :
            continue
        if sum(k.startswith("O:") for k in combo) > 1:
            sets = [set(k[2:]) for k in combo if k.startswith("O:")]
            if any(a & b for a, b in itertools.combinations(sets, 2)):
                continue
        for with_log in (False, True):
            cols = [[part(data[c][1], c, k) for k in combo] for c in DISCREPANT]
            coeff, lam, res = fit(cols, delta, with_log, scale)
            rel = [abs(r)/s for r, s in zip(res, scale)]
            out.append(dict(hyp="+".join(combo), log=with_log, nparam=2*n+with_log, maxrel=max(rel),
                            alpha=";".join(f"{1+a:.4f}" for a in coeff), lam=round(lam, 3),
                            **{f"rel_{c}": round(r, 5) for c, r in zip(DISCREPANT, rel)}))
out.sort(key=lambda d: d["maxrel"])
for d in out[:20]:
    print(f"{d['hyp']:16s} log={d['log']!s:5s} np={d['nparam']} max={d['maxrel']:.4f} alpha={d['alpha']} lam={d['lam']} {[d['rel_'+c] for c in DISCREPANT]}")
with open(Path(__file__).resolve().parents[1]/"data"/"hypotheses_categories.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
