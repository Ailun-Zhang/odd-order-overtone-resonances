"""Figure S3. Residue from the stored numerical records."""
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
R7 = ROOT / "pair_and_models/scalar_kerr" / "data"
sys.path.insert(0, str(HERE))
import pubstyle
import figcheck

pubstyle.apply(8.0)
mpl.rcParams["axes.labelsize"] = 8.5            # all text 7-8.5 pt at print size
mpl.rcParams["xtick.minor.width"] = mpl.rcParams["ytick.minor.width"] = 0.6    # every stroke >= 0.6 pt
P = pubstyle.PALETTE
C22, DARK, MARK = P["blue"], "#1F1F1F", "#9A9A9A"
FS = 7.6

X_MIN = 2.0e-21                                  # right end of the axis (1 - chi)
Y_MIN, Y_MAX = 6.0e-5, 1.0e-2
X_LAW = 1.0e-6                                   # the matched law and its envelope are drawn for 1 - chi <= X_LAW


def one_minus_chi(eps):
    """1 - chi = 1 - sqrt(1 - eps^2), written without cancellation."""
    eps = np.asarray(eps, float)
    return eps**2 / (1.0 + np.sqrt(1.0 - eps**2))


# ---------------------------------------------------------------- computed residues
sc = pd.read_csv(R7 / "physical_response.csv")
sc = sc[(sc["m"] == 2) & (sc["n"] == 1)].sort_values("epsilon", ascending=False)
x_sc, r_sc = one_minus_chi(sc["epsilon"]), sc["abs_residue"].to_numpy()
assert np.allclose(x_sc[sc["epsilon"].to_numpy() > 0.05], 1 - sc["a"].to_numpy()[sc["epsilon"].to_numpy() > 0.05])
pf = sc.set_index("a")["pole_fraction_amplitude"]
print("pole fraction at chi = 0, .5, .7, .8, .9:", [round(float(pf.loc[c]), 4) for c in (0.0, 0.5, 0.7, 0.8, 0.9)])

dp = pd.read_csv(R7 / "deep_residue_scaling.csv")
dp = dp[dp["m"] == 2].sort_values("epsilon", ascending=False)
x_dp, r_dp = dp["one_minus_chi"].to_numpy(), dp["abs_Kpole"].to_numpy()
assert np.allclose(x_dp, one_minus_chi(dp["epsilon"]), rtol=1e-9)
for e, r in zip(dp["epsilon"], r_dp):                       # the two calculations agree where they meet
    j = np.argmin(np.abs(np.log(sc["epsilon"].to_numpy() / e)))
    if abs(np.log(sc["epsilon"].to_numpy()[j] / e)) < 1e-6:
        assert abs(r_sc[j] / r - 1) < 1e-3, (e, r_sc[j], r)
        print(f"  eps = {e:.3e}: scan {r_sc[j]:.6e}, multidomain {r:.6e}")

# ---------------------------------------------------------------- matched law, continued periodically in log eps
cy = pd.read_csv(R7 / "matched_l2m2_cycle.csv").sort_values("phase_minus_2delta_log_d")
ph, kr = cy["phase_minus_2delta_log_d"].to_numpy(), cy["Kres_abs"].to_numpy()
lg = cy["log_2epsilon"].to_numpy()
DELTA = 0.945958469179                           # m = 2
assert np.allclose(np.mod(-2 * DELTA * lg, 2 * np.pi), np.mod(ph, 2 * np.pi), atol=1e-6)
ph_p = np.r_[ph - 2 * np.pi, ph, ph + 2 * np.pi]
kr_p = np.r_[kr, kr, kr]


def r1_matched(eps):
    return np.interp(np.mod(-2 * DELTA * np.log(2 * np.asarray(eps, float)), 2 * np.pi), ph_p, kr_p)


deep_law = dp["epsilon"].to_numpy() <= 1e-4
err = np.abs(r1_matched(dp["epsilon"].to_numpy()[deep_law]) / dp["abs_Kpole_matched"].to_numpy()[deep_law] - 1)
assert err.max() < 1e-3, err.max()
ENV = (kr.min(), kr.max())
print(f"matched law: periodic continuation reproduces the tabulated matched |R_1| to {err.max():.1e}; "
      f"envelope {ENV[0]:.4e} ... {ENV[1]:.4e}")
print(f"scan |R_1| = {r_sc.min():.3e} ... {r_sc.max():.3e}; multidomain {r_dp.min():.3e} ... {r_dp.max():.3e}")

# ---------------------------------------------------------------- figure
W_IN, H_IN = pubstyle.WIDTH["aps1"], 2.25
L, B, R, T = 0.50, 0.36, 0.10, 0.06              # margins (inches)
fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes([L / W_IN, B / H_IN, 1 - (L + R) / W_IN, 1 - (B + T) / H_IN])
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1.0, X_MIN)                          # extremality to the right
ax.set_ylim(Y_MIN, Y_MAX)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(top=False, right=False, which="both")
ax.xaxis.set_major_locator(FixedLocator([1e0, 1e-4, 1e-8, 1e-12, 1e-16, 1e-20]))
ax.xaxis.set_minor_locator(FixedLocator([10.0**k for k in range(-21, 0) if k % 4]))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticklabels([r"$1$"] + [rf"$10^{{-{k}}}$" for k in (4, 8, 12, 16, 20)])
ax.yaxis.set_major_locator(FixedLocator([1e-4, 1e-3, 1e-2]))
ax.yaxis.set_minor_locator(FixedLocator([m * 10.0**k for k in (-5, -4, -3) for m in range(2, 10)]))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_yticklabels([r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$"])
ax.set_xlabel(r"$1-\chi$", labelpad=2)
ax.set_ylabel(r"first-overtone residue $|R_1|$", labelpad=3)

# spins of interest
for xm in (1 - 0.69, 1 - 0.998):
    ax.axvline(xm, color=MARK, lw=0.6, ls=(0, (1.0, 1.6)), zorder=0)

# analytic: envelope band and the matched law
ax.fill_between([X_LAW, X_MIN], ENV[0], ENV[1], color=C22, alpha=0.16, lw=0, zorder=1)
eps_law = np.logspace(np.log10(np.sqrt(2 * X_LAW)), np.log10(np.sqrt(2 * X_MIN)) - 0.02, 3000)
ax.plot(one_minus_chi(eps_law), r1_matched(eps_law), color="black", lw=0.6, zorder=3)

# computed residues
ax.plot(x_sc, r_sc, ls="none", marker="o", ms=2.6, mfc=C22, mec=C22, mew=0.6, zorder=4)
ax.plot(x_dp, r_dp, ls="none", marker="o", ms=2.8, mfc="none", mec=C22, mew=0.6, zorder=4)

# spin labels, rotated along the dotted lines near the bottom (the data lie high on the left)
for xm, lab in ((1 - 0.69, r"$\chi=0.69$"), (1 - 0.998, r"$\chi=0.998$")):
    ax.annotate(lab, (xm, Y_MIN), xytext=(1.5, 3.8), textcoords="offset points", rotation=90, color=DARK,
                fontsize=FS - 0.4, ha="left", va="bottom")


def style_audit(fig):
    """Font sizes of all visible text and the thinnest stroke (curves, markers, spines, ticks), in points."""
    fig.canvas.draw()
    sizes = [t.get_fontsize() for t in fig.findobj(mpl.text.Text) if t.get_visible() and t.get_text().strip()]
    strokes = []
    for a in fig.axes:
        for ln in a.get_lines():
            if ln.get_linestyle() not in ("None", "none", " ", ""):
                strokes.append(ln.get_linewidth())
            if ln.get_marker() not in (None, "None", "none", ""):
                strokes.append(ln.get_markeredgewidth())
        strokes += [sp.get_linewidth() for sp in a.spines.values() if sp.get_visible()]
        for axis in (a.xaxis, a.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                if tk.tick1line.get_visible():
                    strokes.append(tk.tick1line.get_markeredgewidth())
    strokes += [ln.get_linewidth() for ln in fig.lines]
    return (min(sizes), max(sizes)), min(strokes)


(fmin, fmax), smin = style_audit(fig)
print(f"fonts {fmin:.1f}-{fmax:.1f} pt, thinnest stroke {smin:.2f} pt")
assert 7.0 <= fmin and fmax <= 8.5 and smin >= 0.6
problems = figcheck.check_and_save(fig, "figS3_residue", OUTPUT)
fig.savefig(OUTPUT / "figS3_residue.png", dpi=600)
