"""Figure 4. Nr test from the stored numerical records."""
import csv
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = ROOT / "generated" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
import pubstyle

pubstyle.apply(8.0)
mpl.rcParams["axes.labelsize"] = 8.5
mpl.rcParams["xtick.minor.width"] = mpl.rcParams["ytick.minor.width"] = 0.6
P = pubstyle.PALETTE
C_TH, C_NR, DARK, MARK = P["blue"], P["vermillion"], "#1F1F1F", "#8A8A8A"
FS = 7.6

# ---------------------------------------------------------------- theory
extended = "--extended" in sys.argv or "--latest" in sys.argv
theory_file = ROOT / "couplings/same_sign.csv" if extended else HERE / "same_sign_quoted.csv"
with theory_file.open(encoding="utf8") as stream:
    theory = {float(r["chi"]): complex(float(r["real"]), float(r["imag"]))
              for r in csv.DictReader(stream) if r.get("channel","Z66_000") == "Z66_000"}
chis = np.array(sorted(theory))
zth = np.array([theory[c] for c in chis])
re_i, im_i = CubicSpline(chis, zth.real), CubicSpline(chis, zth.imag)   # leave-one-out error at the nodes < 1e-5
xs = np.linspace(chis.min(), chis.max(), 500)
zs = re_i(xs) + 1j * im_i(xs)

# ---------------------------------------------------------------- numerical relativity
FD = ROOT / "nr_product_test/regression" / "figure_data"
rows = list(csv.DictReader(open(FD / ("final_table.csv" if extended else "paper_table.csv"), encoding="utf-8")))
riv = list(csv.DictReader(open(FD / "rivals.csv", encoding="utf-8")))
insp = {r["sim"]: float(r["abs"]) for r in riv if r["quantity"].startswith("NR raw h66/h22^3 at t = -30")}
SERIES = ("0001", "0002", "0003", "0004")            # equal masses, equal spins: the spin series
JIT = {}
SKIP = ("0305", "0005", "0006", "0007")    # same remnant spin as 0001 (agree with it to 1%) or noisy: Supplemental Material

fig, ax = plt.subplots(figsize=(pubstyle.WIDTH["aps1"], 2.55))
fig.subplots_adjust(left=0.16, right=0.975, top=0.97, bottom=0.165)

z0 = theory[0.0]
ax.axhline(abs(z0), color=MARK, lw=0.8, ls=(0, (1.2, 1.6)), zorder=1)
ax.plot(xs, np.abs(zs), color=C_TH, lw=1.4, zorder=3)

for r in rows:
    name = r["simulation"].split(":")[-1]
    if name in SKIP:
        continue
    chi, med = float(r["chi_f"]), float(r["final_abs_Z66"])
    lo, hi = float(r["final_abs_lo68"]), float(r["final_abs_hi68"])
    x = chi + JIT.get(name, 0.0)
    main = name in SERIES
    kw = dict(marker="o", ms=4.6 if main else 3.6, mfc=C_NR if main else "white", mec=C_NR, mew=0.9, ls="none",
              ecolor=C_NR, elinewidth=0.8, capsize=1.7, capthick=0.8, zorder=6 if main else 5)
    ax.errorbar(x, med, yerr=[[med - lo], [hi - med]], **kw)

ax.set_xlim(-0.02, 0.97)
ax.set_ylim(0.0195, 0.0435)
ax.set_xlabel(r"remnant spin $\chi_f$")
ax.set_ylabel(r"coefficient of $h_{22}^3$ in $h_{66}$")
ax.set_yticks([0.02, 0.03, 0.04])
ax.minorticks_on()

ax.text(0.60, abs(z0) + 0.0004, "Schwarzschild", ha="center", va="bottom", fontsize=FS, color="#555555")
ax.text(0.30, 0.0384, "third-order Kerr", ha="center", va="top", fontsize=FS, color=C_TH, rotation=-7)
ax.text(0.765, 0.0366, "numerical relativity", ha="center", va="center", fontsize=FS, color=C_NR)

# ---------------------------------------------------------------- inset: ratio to theory
ins = ax.inset_axes([0.135, 0.09, 0.40, 0.36])
ins.axhline(1.0, color=C_TH, lw=1.2, zorder=2)
for r in rows:
    name = r["simulation"].split(":")[-1]
    if name in SKIP:
        continue
    chi, th = float(r["chi_f"]), float(r["theory_abs"])
    med, lo, hi = float(r["final_abs_Z66"]) / th, float(r["final_abs_lo68"]) / th, float(r["final_abs_hi68"]) / th
    ins.errorbar(chi, med, yerr=[[med - lo], [hi - med]], marker="o", ms=3.4, mfc=C_NR, mec=C_NR, mew=0.8, ls="none",
                 ecolor=C_NR, elinewidth=0.8, capsize=1.6, capthick=0.8, zorder=5)
ins.set_xlim(0.655, 0.89)
ins.set_ylim(0.945, 1.055)
ins.set_xticks([0.7, 0.8])
ins.set_yticks([0.95, 1.0, 1.05])
ins.tick_params(labelsize=7.0, length=2.2, width=0.6)
ins.tick_params(which="minor", length=0)
ins.set_title("ratio to theory", fontsize=FS, pad=2.5)
for sp in ins.spines.values():
    sp.set_linewidth(0.6)

fig.savefig(OUTPUT / ("fig4_nr_latest.pdf" if extended else "fig4_nr_test.pdf"))
fig.savefig(OUTPUT / ("fig4_nr_latest.png" if extended else "fig4_nr_test.png"), dpi=450)
print("saved; theory spins", list(chis))
