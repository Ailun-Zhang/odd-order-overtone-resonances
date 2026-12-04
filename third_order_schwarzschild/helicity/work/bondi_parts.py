'offset: Bondi-frame pieces sqrt6*(c0+D) of each part (finite Lie shift plus shear/news contact).'
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hypotheses import ky, load
DATA = Path(__file__).resolve().parents[1] / "data"
CH = {"00c0": ("ref", "00", "0c0", None), "01c0": ("ref", "01", "0c0", "1c0"),
      "01c1": ("ref", "01", "1c1", "0c1"), "11c1": ("a73", "11", "1c1", None),
      "00c1": ("ref", "00", None, "0c1"), "11c0": ("a69", "11", None, "1c0")}

def bondi(c, tag):
    with np.load(DATA / f"end_{c}_{tag}.npz") as d:
        return complex(d["coeff"][0]), complex(d["D"])

def fmt(z): return f"{z.real:+.6f}{z.imag:+.6f}i"
for c, (g, P, O, N) in CH.items():
    full = load(c, g)[0]
    c0n, Dn = bondi(c, f"{g}_lf-none")
    s6 = np.sqrt(6)
    line = f"{c}: delta {fmt(ky(c)-full)} | direct shift {fmt(s6*c0n)} contact {fmt(s6*Dn)}"
    for lab, p in (("P", P), ("O", O), ("N", N)):
        if p is None: continue
        c0, D = bondi(c, f"{g}_lf-only-{p}")
        line += f" | {lab}({p}) shift {fmt(s6*(c0-c0n))} contact {fmt(s6*(D-Dn))}"
        if lab == "O":
            for ell in (0, 1, 2):
                c0l, Dl = bondi(c, f"{g}_lf-only-{p}-{ell}")
                line += f" [L{ell} shift {fmt(s6*(c0l-c0n))} contact {fmt(s6*(Dl-Dn))}]"
    print(line)
