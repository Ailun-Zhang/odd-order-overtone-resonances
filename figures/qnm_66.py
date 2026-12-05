"""Continue the (6,6) modes and the fourth (4,4) overtone for the frequency windows of Fig. 1."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "spectrum/continued_fractions" / "work" / "solver"))
from leaver import solve  # noqa: E402

OUT_CHI = (0.0, 0.6864, 0.69, 0.7)
grid = np.unique(np.round(np.concatenate([np.arange(0.0, 0.69, 0.01), [0.6864, 0.69, 0.70]]), 6))
DATA = ROOT / "spectrum/continued_fractions" / "data"


def schw(l, n):
    """Schwarzschild seed from an azimuthally degenerate track."""
    q = list(csv.DictReader((DATA / f"qnm_{l}{l - 2}{n}.csv").open(encoding="utf-8-sig")))
    r0 = [r for r in q if abs(float(r["chi"])) < 1e-12][0]
    return complex(float(r0["Re"]), float(r0["Im"]))


rows = []
for l, ns in ((6, range(5)), (4, [4])):
    for n in ns:
        w = schw(l, n) if n < 4 else 2 * schw(l, 3) - schw(l, 2)
        A = None
        for chi in grid:
            w, A = solve(l, l, n, float(chi), w, A, N=1800 if chi == 0 else None)
            if chi == 0 and n == 4:
                print(f"  ({l},{l},4) Schwarzschild root from extrapolated seed: {w:.6f}")
            if any(abs(chi - c) < 1e-9 for c in OUT_CHI):
                w2, _ = solve(l, l, n, float(chi), w, A, N=4000)
                rows.append(dict(l=l, m=l, n=n, chi=float(chi), omega_re=w2.real, omega_im=w2.imag,
                                 delta_depth_abs=abs(w2 - w)))
                print(f"({l},{l},{n}) chi={chi:.4f}: {w2.real:.6f} {w2.imag:+.6f}i  depth diff {abs(w2 - w):.1e}")
                w = w2

with (HERE / "fig1_ladder_qnm66.csv").open("w", encoding="utf-8", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    wr.writeheader()
    wr.writerows(r for r in rows if r["chi"] in [0.7])

with (HERE/"qnm_66_study.csv").open("w",encoding="utf8",newline="") as stream:
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader();writer.writerows(rows)
