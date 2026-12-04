'Plot the matched scalar laws and converged full Kerr pole residues.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
SCALAR_KERR_DIR = (_RELEASE_ROOT / 'pair_and_models/scalar_kerr')
DATA = ROOT / "data"
sys.dont_write_bytecode = True
os.environ["MPLCONFIGDIR"] = str(ROOT / "work/.runtime/matplotlib")
sys.path.insert(0, str(ROOT / "work/derivative"))
from wave_map import MatchedScalar, MatchedWaveMap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def full_domain_rows(path, degree_column, degree):
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            eps = float(row["epsilon"])
            if int(row[degree_column]) == degree and 1e-10 <= eps <= 1e-5:
                yield eps, complex(float(row["R_re"]), float(row["R_im"]))


def main():
    scalar, derivative = MatchedScalar(m=2), MatchedWaveMap(m=2)
    panels = [
        ("real_scalar", r"Real scalar   $\phi^3$", "#246482",
         lambda eps: scalar.calculate(np.log(2*eps))["Kres"],
         SCALAR_KERR_DIR / "data/matched_multidomain_l2m2.csv", "degree_subdomain", 28),
        ("wave_map", r"Two real scalars   $\bar Z\,(\nabla Z)^2$", "#974a29",
         lambda eps: derivative.response(eps)["R"],
         DATA / "derivative_full_kerr.csv", "degree", 26),
    ]
    figure, axes = plt.subplots(2, 1, figsize=(8, 5.3), sharex=True, sharey=True)
    figure.subplots_adjust(left=.12, right=.97, bottom=.12, top=.84, hspace=.40)
    figure.suptitle("Kerr exterior matching restores the pole residue",
                    x=.12, y=.978, ha="left", fontsize=16, fontweight="bold")
    figure.legend(handles=[
        Line2D([], [], color="#333333", lw=2, label="Leading matched solution"),
        Line2D([], [], color="#333333", marker="o", linestyle="none",
               markerfacecolor="white", label="Full Kerr"),
        Line2D([], [], color="#666666", ls="--", lw=1.1, label="Pure throat"),
    ], loc="upper left", bbox_to_anchor=(.11, .925), ncol=3, frameon=False, fontsize=9)
    rows = []
    for ax, (key, label, color, calculate, path, column, degree) in zip(axes, panels):
        eps_grid = np.geomspace(1e-5, 1e-10, 401)
        matched = [(eps, calculate(eps)) for eps in eps_grid]
        full = sorted(full_domain_rows(path, column, degree), reverse=True)
        if not full:
            raise ValueError(f"No full-domain measurements found for {key}")
        pure = [(eps_grid[0], 0j), (eps_grid[-1], 0j)]
        for kind, series in [("matched", matched), ("full_kerr", full), ("pure", pure)]:
            for eps, residue in series:
                rows.append((key, kind, eps, residue.real, residue.imag, abs(residue)))
        ax.plot(*zip(*[(eps, 1e4*abs(r)) for eps,r in matched]), color=color, lw=2)
        ax.plot(*zip(*[(eps, 1e4*abs(r)) for eps,r in full]), color=color, linestyle="none",
                marker="o", markerfacecolor="white", markeredgewidth=1.2, markersize=4.5)
        ax.axhline(0, color="#666666", lw=1.1, ls="--")
        ax.set_xscale("log")
        ax.set_xlim(1.07e-5, .93e-10)
        ax.set_ylim(-.13, 3.94)
        ax.set_yticks([0, 1, 2, 3])
        ax.set_ylabel(r"$10^4\,|R|$", fontsize=11)
        ax.set_title(label, loc="left", fontsize=11, pad=6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.20)
    axes[-1].set_xlabel(r"Departure from extremality  $\epsilon=\sqrt{1-\chi^2}$", fontsize=10)
    figure.savefig(DATA / "kerr_residue_scaling.png", dpi=170, facecolor="white")
    plt.close(figure)
    with (DATA / "kerr_residue_scaling.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["vertex", "boundary_model", "epsilon", "R_re", "R_im", "R_abs"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
