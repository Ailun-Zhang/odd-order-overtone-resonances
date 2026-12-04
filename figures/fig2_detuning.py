"""Figure 2. Detuning from the stored numerical records."""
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
R2 = ROOT / "spectrum/continued_fractions" / "data"
R3 = ROOT / "spectrum/ladder" / "data"
sys.path.insert(0, str(HERE))
import pubstyle
import figcheck

pubstyle.apply(8.0)
mpl.rcParams["axes.labelsize"] = 8.5            # all text 7-8.5 pt at print size
mpl.rcParams["xtick.minor.width"] = mpl.rcParams["ytick.minor.width"] = 0.6    # every stroke >= 0.6 pt
P = pubstyle.PALETTE
C22, C33, C44, CQ = P["blue"], P["green"], P["vermillion"], "#505050"
DARK, MARK = "#1F1F1F", "#9A9A9A"
FS = 7.6
DASH = (0, (4.0, 1.8))

X_MIN = 2.0e-13                                  # right end of the axis (1 - chi)
SMOOTH = 0.1344762671                            # d = SMOOTH * eps^2 (smooth near-extremal expansion, (2,2))
FLOOR22 = (1.0440e-5, 1.6940e-5)                 # far-zone matching, (2,2): range of the log-periodic oscillation
Y_MIN, Y_MAX = 3.0e-7, 1.6                       # just below the lowest plotted value; room for the quadratic label


def one_minus_chi(eps):
    """1 - chi = 1 - sqrt(1 - eps^2), written without cancellation."""
    eps = np.asarray(eps, float)
    return eps**2 / (1.0 + np.sqrt(1.0 - eps**2))


# ---------------------------------------------------------------- (2,2): I0 + I0 - I0* -> I1
nd = pd.read_csv(R2 / "named_detunings.csv")
nd = nd[nd["target_n"] == 1]
x_grid, d_grid = one_minus_chi(nd["eps"]), nd["q"].to_numpy()
X_GRID_END = x_grid.min()                        # 1 - chi = 1e-5 (chi = 0.99999)
mst = pd.read_csv(R3 / "zdm_mst.csv")
x_mst, d_mst = mst["one_minus_chi"].to_numpy(float), mst["relative"].to_numpy(float)
dn = pd.read_csv(R2 / "deep_named_detunings.csv")
dn = dn[dn["target_n"] == 1]
x_dn, d_dn = one_minus_chi(dn["eps"]), dn["q"].to_numpy()

# independent calculations agree where they overlap
for xs, ds, tag in ((x_mst, d_mst, "MST"), (x_dn, d_dn, "matched")):
    for x, d in zip(xs, ds):
        j = np.argmin(np.abs(np.log(x_grid / x)))
        if abs(np.log(x_grid[j] / x)) < 1e-6:
            assert abs(d / d_grid[j] - 1) < 1e-6, (tag, x, d, d_grid[j])

# line: grid plus all extra points inside the grid range; circles: points beyond the grid
x_all = np.concatenate([x_grid, x_mst, x_dn])
d_all = np.concatenate([d_grid, d_mst, d_dn])
o = np.argsort(-x_all)
x_all, d_all = x_all[o], d_all[o]
keep = np.r_[True, np.abs(np.diff(np.log(x_all))) > 1e-6]  # drop duplicates
x_all, d_all = x_all[keep], d_all[keep]
on_line = x_all >= X_GRID_END * (1 - 1e-9)
x22_line, d22_line = x_all[on_line], d_all[on_line]
# beyond the grid: two independent high-precision calculations, drawn with different symbols
beyond = lambda x: (x < X_GRID_END * (1 - 1e-9)) & (x >= X_MIN)
x22_ode, d22_ode = x_dn[beyond(x_dn)], d_dn[beyond(x_dn)]       # direct integration of the radial equation
x22_mst, d22_mst = x_mst[beyond(x_mst)], d_mst[beyond(x_mst)]   # full MST recurrence
d22_deep = np.r_[d22_ode, d22_mst]
print(f"(2,2): {on_line.sum()} points on the line; beyond chi = 0.99999: {len(x22_ode)} integration points and "
      f"{len(x22_mst)} MST points with 1-chi >= {X_MIN:g}")
print(f"       near-extremal d range {d22_deep.min():.4e} ... {d22_deep.max():.4e}  (floor band {FLOOR22})")

# ---------------------------------------------------------------- (3,3) and quadratic
dvs = pd.read_csv(R3 / "detuning_vs_spin.csv")
s33 = dvs[dvs["product"] == "33_cubic_000_to_1"].sort_values("chi")
x33, d33 = 1.0 - s33["chi"].to_numpy(), s33["d"].to_numpy()
qa = dvs[dvs["product"] == "220+220_to_440"].sort_values("chi")
qb = dvs[dvs["product"] == "220+220_to_441"].sort_values("chi")
assert np.allclose(qa["chi"].to_numpy(), qb["chi"].to_numpy())
xq = 1.0 - qa["chi"].to_numpy()
dq = np.minimum(qa["d"].to_numpy(), qb["d"].to_numpy())
print(f"quadratic: nearest-rung d = {dq.min():.3f} ... {dq.max():.3f}; (3,3) d down to {d33.min():.2e}")

# ---------------------------------------------------------------- (4,4): 2 w440 - conj(w440) - w441
a = pd.read_csv(R2 / "qnm_440.csv")
b = pd.read_csv(R2 / "qnm_441.csv")
assert np.allclose(a["chi"].to_numpy(), b["chi"].to_numpy())
w0 = a["Re"].to_numpy() + 1j * a["Im"].to_numpy()
w1 = b["Re"].to_numpy() + 1j * b["Im"].to_numpy()
x44, d44 = one_minus_chi(a["eps"]), np.abs(2 * w0 - np.conj(w0) - w1) / (-w1.imag)
d4 = pd.read_csv(R2 / "deep_440_cubic.csv")
x44d_all, d44d_all = one_minus_chi(d4["eps"]), d4["q"].to_numpy()
j = np.argmin(np.abs(np.log(x44d_all / x44.min())))
assert abs(d44d_all[j] / d44[np.argmin(x44)] - 1) < 1e-5                  # deep file reproduces the grid end
sel = (x44d_all < x44.min() * (1 - 1e-9)) & (x44d_all >= X_MIN)
print(f"(4,4): Schwarzschild d = {d44[np.argmax(x44)]:.4f}; chi = 0.99999 d = {d44.min():.4e}; "
      f"near-extremal floor (not plotted, caption) {np.round(d44d_all[sel], 13)}")

# ---------------------------------------------------------------- figure
W_IN, H_IN = pubstyle.WIDTH["aps1"], 2.25
L, B, R, T = 0.50, 0.36, 0.10, 0.06              # margins (inches)
AX = [L / W_IN, B / H_IN, 1 - (L + R) / W_IN, 1 - (B + T) / H_IN]
fig = plt.figure(figsize=(W_IN, H_IN))
ax = fig.add_axes(AX)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(1.0, X_MIN)                          # extremality to the right
ax.set_ylim(Y_MIN, Y_MAX)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.tick_params(top=False, right=False, which="both")
ax.xaxis.set_major_locator(FixedLocator([1e0, 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12]))
ax.xaxis.set_minor_locator(FixedLocator([10.0**k for k in range(-13, 0)]))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.yaxis.set_major_locator(FixedLocator([10.0**k for k in range(-6, 1)]))
ax.yaxis.set_minor_locator(FixedLocator([]))
ax.set_xticklabels([r"$1$"] + [rf"$10^{{-{k}}}$" for k in (2, 4, 6, 8, 10, 12)])
ax.set_yticklabels([rf"$10^{{-{k}}}$" for k in (6, 5, 4, 3, 2, 1)] + [r"$1$"])
ax.set_xlabel(r"$1-\chi$", labelpad=2)
ax.set_ylabel(r"relative detuning $d$", labelpad=3)

# spins of interest
for xm in (1 - 0.69, 1 - 0.998):
    ax.axvline(xm, color=MARK, lw=0.6, ls=(0, (1.0, 1.6)), zorder=0)

# analytic results
ax.fill_between([1e-4, X_MIN], FLOOR22[0], FLOOR22[1], color=C22, alpha=0.16, lw=0, zorder=1)
xs = np.logspace(-1, -5, 200)
ax.plot(xs, SMOOTH * xs * (2 - xs), color="black", lw=0.8, ls=DASH, zorder=5)

# numerical detunings
ax.plot(xq, dq, color=CQ, lw=1.0, zorder=3)
ax.plot(x44, d44, color=C44, lw=1.0, zorder=3)
ax.plot(x33, d33, color=C33, lw=1.0, zorder=3)
ax.plot(x22_line, d22_line, color=C22, lw=1.3, zorder=4)
ax.plot(x22_ode, d22_ode, ls="none", marker="o", ms=2.6, mfc=C22, mec=C22, mew=0.6, zorder=4)
ax.plot(x22_mst, d22_mst, ls="none", marker="o", ms=4.6, mfc="none", mec=C22, mew=0.7, zorder=4)
lowest = min(d22_line.min(), d33.min(), d44.min(), SMOOTH * xs[-1] * (2 - xs[-1]))
assert Y_MIN < lowest < 10 * Y_MIN and dq.max() < Y_MAX
print(f"lowest plotted value {lowest:.3e} (lower limit {Y_MIN:g})")

# direct labels; the (3,3) and (4,4) curves end 0.2 decades apart, so their labels are staggered up and down
ax.text(3e-9, 3.6e-5, r"$(2,2)$", color=C22, fontsize=FS, ha="center", va="bottom")
ax.annotate(r"$(3,3)$", (x33.min(), d33[np.argmin(x33)]), xytext=(3.0, 3.2), textcoords="offset points",
            color=C33, fontsize=FS, ha="left", va="center")
ax.annotate(r"$(4,4)$", (x44.min(), d44[np.argmin(x44)]), xytext=(3.0, -3.2), textcoords="offset points",
            color=C44, fontsize=FS, ha="left", va="center")
ax.annotate("quadratic", (xq.min(), dq[np.argmin(xq)]), xytext=(3.0, 0.0), textcoords="offset points",
            color=CQ, fontsize=FS, ha="left", va="center")
for xm, lab in ((1 - 0.69, r"$\chi=0.69$"), (1 - 0.998, r"$\chi=0.998$")):
    # raised 3.8 pt above the axis so the inward ticks (3 pt) stay clear of the descender of chi
    ax.annotate(lab, (xm, Y_MIN), xytext=(2.0, 3.8), textcoords="offset points", color=DARK, fontsize=FS - 0.4,
                ha="left", va="bottom")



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
problems = figcheck.check_and_save(fig, "fig2_detuning", OUTPUT)
fig.savefig(OUTPUT / "fig2_detuning.png", dpi=600)
