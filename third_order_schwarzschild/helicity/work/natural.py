"offset: fixed ('natural') alternatives, no fitted parameters; residual |z_alt - z_KY|/|z_KY| per channel."
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hypotheses import load, ky, row
from hypotheses2 import CAT
CH = ["00c0", "01c0", "01c1", "11c1"]
GRID = {"00c0": "ref", "01c0": "ref", "01c1": "ref", "11c1": "a73"}
data = {c: load(c) for c in CH}

def P(c, key):
    parts = data[c][1]
    if key in CAT[c]:
        return parts[CAT[c][key]][0]
    if key.startswith("O:"):
        return sum(parts[f"{CAT[c]['O']}:{l}"][0] for l in map(int, key[2:]))
    return 0j

def lip(c, side):
    return row(c, f"{GRID[c]}_lip-{CAT[c]['O']}-{side}")[0]

alts = {
 "ours (mean of lips)": lambda c: data[c][0],
 "on-axis pair x 1/2": lambda c: data[c][0] - .5*P(c, "O"),
 "on-axis pair x 2": lambda c: data[c][0] + P(c, "O"),
 "on-axis pair x 0": lambda c: data[c][0] - P(c, "O"),
 "on-axis L<=1 x 0": lambda c: data[c][0] - P(c, "O:01"),
 "on-axis L>=2 x 0": lambda c: data[c][0] - P(c, "O:234"),
 "on-axis L<=1 x 2": lambda c: data[c][0] + P(c, "O:01"),
 "on-axis L>=2 x 2": lambda c: data[c][0] + P(c, "O:234"),
 "on-axis monopole x -1": lambda c: data[c][0] - 2*P(c, "O:0"),
 "on-axis dipole x 0": lambda c: data[c][0] - P(c, "O:1"),
 "positive pair x 0": lambda c: data[c][0] - P(c, "P"),
 "positive pair x 2": lambda c: data[c][0] + P(c, "P"),
 "direct x 2": lambda c: data[c][0] + P(c, "D"),
 "direct x 1/2": lambda c: data[c][0] - .5*P(c, "D"),
 "one-sided cut, plus": lambda c: lip(c, "plus"),
 "one-sided cut, minus": lambda c: lip(c, "minus"),
}
rows = []
print(f"{'alternative':26s}" + "".join(f"{c:>18s}" for c in CH))
for name, fn in alts.items():
    rel = [abs(fn(c) - ky(c))/abs(ky(c)) for c in CH]
    print(f"{name:26s}" + "".join(f"{r:18.4f}" for r in rel))
    rows.append(dict(alternative=name, **{f"rel_{c}": r for c, r in zip(CH, rel)},
                     **{f"z_{c}": f"{fn(c):.8f}" for c in CH}))
with open(Path(__file__).resolve().parents[1]/"data"/"natural_alternatives.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
