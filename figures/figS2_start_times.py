"""Figure S2. Start times from the stored numerical records."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = ROOT / "generated" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
import pubstyle
import figcheck

pubstyle.apply(8.0)
mpl.rcParams["axes.labelsize"] = 8.5
P = pubstyle.PALETTE
C_TH, GRAY = P["blue"], "#8A8A8A"
SHADES = {"3": "#F0A070", "4": P["vermillion"], "5": "#8C2D04"}
FS = 7.6

quoted = list(csv.DictReader(open(ROOT / "nr_product_test/regression/figure_data/paper_scan.csv", encoding="utf-8")))
early = list(csv.DictReader(open(ROOT / "nr_product_test/regression" / "figure_data" / "scan_z66.csv", encoding="utf-8")))
SIMS = [("0001", "0.69", 8), ("0002", "0.75", 8), ("0003", "0.80", 10), ("0004", "0.86", 12)]

W = pubstyle.WIDTH["aps1"]
fig, grid = plt.subplots(2, 2, figsize=(W, 3.05), sharex=True, sharey=True)
axes = grid.ravel()
fig.subplots_adjust(left=0.150, right=0.985, top=0.935, bottom=0.125, wspace=0.07, hspace=0.24)
for ax, (sim, chi, w0) in zip(axes, SIMS):
    ax.axvspan(w0, w0 + 12, color="#EDEDED", lw=0, zorder=0)
    ax.axhline(1.0, color=C_TH, lw=1.1, zorder=1)
    e = sorted((float(r["t0_Mi"]), float(r["before_ratio"])) for r in early if r["sim"] == sim)
    ax.plot([t for t, _ in e], [v for _, v in e], color=GRAY, lw=1.0, ls=(0, (3, 2)), zorder=2)
    for n6, col in SHADES.items():
        q = sorted((float(r["t0_Mi"]), float(r["M6_1_ratio"])) for r in quoted if r["sim"] == sim and r["N6"] == n6)
        ax.plot([t for t, _ in q], [v for _, v in q], color=col, lw=1.0, marker="o", ms=2.6, zorder=3)
    ax.set_xlim(5, 27)
    ax.set_ylim(0.82, 1.18)
    ax.set_yticks([0.9, 1.0, 1.1])
    ax.set_xticks([8, 14, 20, 26])
    ax.set_title(rf"$\chi_f={chi}$", fontsize=FS, pad=3)
    ax.minorticks_on()
fig.text(0.03, 0.53, "ratio to Kerr coupling", rotation=90, ha="center", va="center", fontsize=8.5)
fig.text(0.567, 0.012, r"start time $t_0/M_{\rm i}$", ha="center", va="bottom", fontsize=8.5)
axes[1].text(6.0, 0.842, "incomplete model", color="#5F5F5F", fontsize=FS, ha="left", va="bottom")
axes[0].text(6.0, 1.158, r"$N_6=3,4,5$", color=P["vermillion"], fontsize=FS, ha="left", va="top")

problems = figcheck.check_and_save(fig, "figS2_start_times", OUTPUT)
fig.savefig(OUTPUT / "figS2_start_times.png", dpi=300)
print("problems:", problems)
