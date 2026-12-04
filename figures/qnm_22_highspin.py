"""Continue the gravitational (2,2) modes with two continued-fraction depths."""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "spectrum/continued_fractions" / "work" / "solver"))
from leaver import solve  # noqa: E402

STEP = 0.0025
TOP = 0.99
DEPTHS = (6000, 12000)
if len(sys.argv) > 2:      # optional: top spin and step, for exploratory tables (written to qnm_22_highspin_<top>.csv)
    TOP, STEP = float(sys.argv[1]), float(sys.argv[2])
OUT = "qnm_22_highspin.csv" if len(sys.argv) <= 2 else f"qnm_22_highspin_{TOP}.csv"


def start():
    rows = list(csv.DictReader((ROOT / "pair_and_models/pair" / "data" / "qnm_22_tracks.csv").open(encoding="utf-8-sig")))
    out = {}
    for r in rows:
        if abs(float(r["chi"]) - 0.95) < 1e-12 and int(r["n"]) in (0, 1):
            out[int(r["n"])] = complex(float(r["omega_re"]), float(r["omega_im"]))
    return out


def main():
    modes = start()
    # the starting point itself, re-solved at the depths used here, checks the continuation against the table
    grid = np.round(np.arange(0.95, TOP + 1e-12, STEP), 6)
    rows = []
    for chi in grid:
        for n in (0, 1):
            seed = modes[n]
            w, A = solve(2, 2, n, float(chi), seed, N=DEPTHS[0])
            w2, _ = solve(2, 2, n, float(chi), w, A, N=DEPTHS[1])
            assert abs(w2 - seed) < 0.03, (chi, n, seed, w2)
            modes[n] = w2
            rows.append(dict(chi=float(chi), n=n, omega_re=w2.real, omega_im=w2.imag, delta_depth_abs=abs(w - w2)))
        assert modes[1].imag < modes[0].imag < 0, (chi, modes)
    with (HERE / OUT).open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    t0 = start()
    first = {r["n"]: complex(r["omega_re"], r["omega_im"]) for r in rows if abs(r["chi"] - 0.95) < 1e-12}
    print("re-solved 0.95 against the table:", max(abs(first[n] - t0[n]) for n in (0, 1)))
    print("largest depth difference:", max(r["delta_depth_abs"] for r in rows))
    for chi in [c for c in (0.95, 0.96, 0.97, 0.98, 0.985, 0.99, 0.9925, 0.995, 0.9975) if c <= TOP + 1e-12]:
        w0 = next(complex(r["omega_re"], r["omega_im"]) for r in rows if abs(r["chi"] - chi) < 1e-9 and r["n"] == 0)
        w1 = next(complex(r["omega_re"], r["omega_im"]) for r in rows if abs(r["chi"] - chi) < 1e-9 and r["n"] == 1)
        d = 2 * w0 - np.conj(w0) - w1
        eps = np.sqrt(1 - chi * chi)
        kap = eps / (2 * (1 + eps))
        print(f"chi={chi}: w220={w0.real:.10f}{w0.imag:+.10f}i  w221={w1.real:.10f}{w1.imag:+.10f}i  "
              f"Delta={d.real:+.7f}{d.imag:+.7f}i  |Delta|={abs(d):.3e}  |Delta|/|Im w221|={abs(d) / abs(w1.imag):.4f}  kappa={kap:.5f}")


if __name__ == "__main__":
    main()
