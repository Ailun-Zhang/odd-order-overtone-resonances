"""Figure S1. Pole from the stored numerical records."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullFormatter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = ROOT / "generated" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
import pubstyle
import figcheck

pubstyle.apply(8.0)
mpl.rcParams["axes.labelsize"] = 8.5
mpl.rcParams["xtick.minor.width"] = mpl.rcParams["ytick.minor.width"] = 0.6
CPT, GUIDE, DARK = "black", "#9A9A9A", "#1F1F1F"
FS = 7.6

pt = pd.read_csv(ROOT / "pair_and_models/barrier" / "data" / "detuning_scan.csv")
pt = pt[(pt["side"] == 1) & (pt["d_target_with_eta_sign"] > 0)].sort_values("d", ascending=False)
dl_pt = pt["Delta_re"].to_numpy() + 1j * pt["Delta_im"].to_numpy()
K_pt = pt["N_re"].to_numpy() + 1j * pt["N_im"].to_numpy()
g_pt = -pt["w1_im"].to_numpy()
d_pt = np.abs(dl_pt) / g_pt
assert np.allclose(d_pt, pt["d"].to_numpy(), rtol=1e-3)
C_pt = K_pt / (1j * dl_pt)
for dd, cc in ((3e-5, 1984), (3e-4, 198.5), (3e-3, 19.96), (0.01, 6.07), (0.047, 1.364), (0.1, 0.664)):
    j = np.argmin(np.abs(np.log(d_pt / dd)))
    assert abs(abs(C_pt[j]) / cc - 1) < 3e-3, (dd, abs(C_pt[j]), cc)
K0_pt = abs(K_pt[np.argmin(d_pt)])
split_pt, drive_pt = np.abs(C_pt) * g_pt / K0_pt, np.abs(K_pt) / K0_pt
assert np.allclose(split_pt * d_pt, drive_pt)
print(f"Poschl-Teller: {len(d_pt)} points, d = {d_pt.min():.1e} ... {d_pt.max():.2f}; |K|/|K_0| = "
      f"{drive_pt.min():.4f} ... {drive_pt.max():.4f}; |C| = {np.abs(C_pt).min():.3f} ... {np.abs(C_pt).max():.0f}")

X_LEFT, X_RIGHT = 0.13, 2.2e-5
Y_MIN, Y_MAX = 0.45, 8.0e4
W_IN, H_IN = pubstyle.WIDTH["aps1"], 2.25
L, B, R, T = 0.50, 0.36, 0.10, 0.06
fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes([L / W_IN, B / H_IN, 1 - (L + R) / W_IN, 1 - (B + T) / H_IN])
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(X_LEFT, X_RIGHT)
ax.set_ylim(Y_MIN, Y_MAX)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(top=False, right=False, which="both")
ax.xaxis.set_major_locator(FixedLocator([1e-1, 1e-2, 1e-3, 1e-4]))
ax.xaxis.set_minor_locator(FixedLocator([m * 10.0**k for k in range(-5, 0) for m in range(2, 10)]))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticklabels([rf"$10^{{-{k}}}$" for k in (1, 2, 3, 4)])
ax.yaxis.set_major_locator(FixedLocator([1e0, 1e1, 1e2, 1e3, 1e4]))
ax.yaxis.set_minor_locator(FixedLocator([]))
ax.set_yticklabels([r"$1$", r"$10$", r"$10^{2}$", r"$10^{3}$", r"$10^{4}$"])
ax.set_xlabel(r"relative detuning $d$", labelpad=2)
ax.set_ylabel(r"normalized amplitude", labelpad=3)

xs = np.logspace(np.log10(X_LEFT), np.log10(X_RIGHT), 50)
ax.plot(xs, 1 / xs, color=GUIDE, lw=0.6, ls=(0, (1.0, 1.6)), zorder=1)
ax.plot(d_pt, split_pt, ls="none", marker="o", ms=4.0, mfc="white", mec=CPT, mew=0.8, zorder=4)
ax.plot(d_pt, drive_pt, ls="none", marker="o", ms=4.0, mfc=CPT, mec=CPT, mew=0.8, zorder=4)

fig.canvas.draw()
p0, p1 = ax.transData.transform([(1e-2, 1e2), (1e-4, 1e4)])
angle = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
xm = 1.1e-3
ax.annotate(r"split amplitude $\propto 1/d$", (xm, 1 / xm), xytext=(-7.0 * np.sin(np.radians(angle)),
            7.0 * np.cos(np.radians(angle))), textcoords="offset points", rotation=angle, rotation_mode="anchor",
            color=DARK, fontsize=FS, ha="center", va="bottom")
ax.text(1.0e-3, 1.75, "drive", color=DARK, fontsize=FS, ha="center", va="bottom")

problems = figcheck.check_and_save(fig, "figS1_pole", OUTPUT)
fig.savefig(OUTPUT / "figS1_pole.png", dpi=600)
print("problems:", problems)
