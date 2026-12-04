'offset: assemble bondi-convention parts (log completed, s0=1) and their log vectors sqrt6*b.'
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hypotheses import load, ky, PAIRS, row

def f(z): return f"{z.real:+.7f}{z.imag:+.7f}i"

rows = []
for channel, grid in [("00c0","ref"),("01c0","ref"),("01c1","ref"),("01c1","a66"),("11c1","a73"),("00c1","ref"),("11c0","a69")]:
    full, parts = load(channel, grid)
    tot = parts["direct"][0] + sum(parts[p][0] for p in PAIRS[channel])
    btot = parts["direct"][1] + sum(parts[p][1] for p in PAIRS[channel])
    print(f"== {channel} [{grid}] full {f(full)}  KY-ours {f(ky(channel)-full)}  closure {abs(tot-full):.1e}  sum b {abs(btot):.1e}")
    for key in ["direct"] + PAIRS[channel]:
        z, b = parts[key]
        print(f"   {key:6s} {f(z)}   sqrt6 b {f(np.sqrt(6)*b)}")
        rows.append(dict(channel=channel, grid=grid, part=key, re=z.real, im=z.imag, s6b_re=(np.sqrt(6)*b).real, s6b_im=(np.sqrt(6)*b).imag))
        if key[1:2] == "c":
            ells = [parts[f"{key}:{l}"] for l in range(5)]
            print(f"          L-closure {abs(sum(e[0] for e in ells)-z):.1e}")
            for l, (zl, bl) in enumerate(ells):
                print(f"      L={l} {f(zl)}   sqrt6 b {f(np.sqrt(6)*bl)}")
                rows.append(dict(channel=channel, grid=grid, part=f"{key}:{l}", re=zl.real, im=zl.imag, s6b_re=(np.sqrt(6)*bl).real, s6b_im=(np.sqrt(6)*bl).imag))
    rows.append(dict(channel=channel, grid=grid, part="full", re=full.real, im=full.imag, s6b_re=0, s6b_im=0))
    rows.append(dict(channel=channel, grid=grid, part="KY", re=ky(channel).real, im=ky(channel).imag, s6b_re=0, s6b_im=0))
with open(Path(__file__).resolve().parents[1]/"data"/"decomposition_bondiconvention.csv","w",newline="") as fh:
    w=csv.DictWriter(fh,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
