"""Figure 1. Ladder from the stored numerical records."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
ROOT = HERE.parent
OUTPUT = ROOT / "generated" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
import pubstyle  # noqa: E402
import figcheck  # noqa: E402

pubstyle.apply(8.0)
mpl.rcParams["axes.labelsize"] = 8.5            # all text 7-8.5 pt at print size
P = pubstyle.PALETTE
MODE, PROD = P["blue"], P["vermillion"]
RUNG = "#7FB6D8"                                 # light tint of MODE for the rung lines
BAND = "#B9D6EB"                                 # paler tint for the 0.1-linewidth bands
DARK = "#1F1F1F"
FS = 7.6
SCALE = 0.1                                      # band half-length in units of gamma_n

# ---------------------------------------------------------------- data at chi = 0.70
CHI = 0.7
tr = pd.read_csv(ROOT / "pair_and_models/pair" / "data" / "qnm_22_tracks.csv")
tr = tr[np.isclose(tr["chi"], CHI)].set_index("n")
I22 = np.array([complex(tr.loc[n, "omega_re"], tr.loc[n, "omega_im"]) for n in range(5)])
w44 = []
for n in range(4):
    q = pd.read_csv(ROOT / "spectrum/continued_fractions" / "data" / f"qnm_44{n}.csv")
    row = q[np.isclose(q["chi"], CHI)]
    assert len(row) == 1
    w44.append(complex(row["Re"].iloc[0], row["Im"].iloc[0]))
t66 = pd.read_csv(HERE / "fig1_ladder_qnm66.csv")
t66 = t66[np.isclose(t66["chi"], CHI)]


def mode(l, n):
    r = t66[(t66["l"] == l) & (t66["n"] == n)]
    assert len(r) == 1
    return complex(r["omega_re"].iloc[0], r["omega_im"].iloc[0])


I44 = np.array(w44 + [mode(4, 4)])
I66 = np.array([mode(6, n) for n in range(5)])
g22, g44, g66 = -I22.imag, -I44.imag, -I66.imag

CUBIC = [((0, 0, 0), 1), ((0, 0, 1), 2), ((0, 1, 0), 2), ((0, 1, 1), 3), ((1, 1, 0), 3), ((1, 1, 1), 4)]
cub = np.array([I22[a] + I22[b] - np.conj(I22[c]) for (a, b, c), _ in CUBIC])
quad = np.array([I22[a] + I22[b] for a, b in [(0, 0), (0, 1), (1, 1)]])
cube = np.array([3 * I22[0]])

# ---------------------------------------------------------------- the statements of the caption, checked on the numbers
d_cub = np.array([abs(w - I22[t]) / g22[t] for w, (_, t) in zip(cub, CUBIC)])
for w, (_, t) in zip(cub, CUBIC):
    assert int(np.argmin(np.abs(-w.imag - g22))) == t                     # on its rung
d_quad = np.array([min(abs(w - I44[j]) / g44[j] for j in range(5)) for w in quad])
for w in quad:
    k = int(np.searchsorted(g44, -w.imag))
    assert 0.3 < (-w.imag - g44[k - 1]) / (g44[k] - g44[k - 1]) < 0.7     # between rungs
d_cube = abs(cube[0] - I66[1]) / g66[1]
dre_cube = (cube[0] - I66[1]).real / g66[1]
assert int(np.argmin(np.abs(-cube[0].imag - g66))) == 1                   # on the level of the first overtone
print(f"cubic d = {np.round(d_cub, 3)}  (range {d_cub.min():.3f}-{d_cub.max():.3f})")
print(f"quadratic min d = {np.round(d_quad, 3)}  (smallest {d_quad.min():.3f})")
print(f"I0^3 vs (6,6,1): d = {d_cube:.3f}, Re offset {dre_cube:+.3f} linewidths")
assert round(d_cub.min(), 2) == 0.05 and round(d_cub.max(), 2) == 0.11
assert round(d_quad.min(), 2) == 0.22 and round(d_cube, 2) == 0.49

# ---------------------------------------------------------------- layout
W_IN, H_IN = pubstyle.WIDTH["aps1"], 2.30
L, G, R, B, T = 0.43, 0.13, 0.27, 0.40, 0.19                # margins and window gap (inches); R holds the n labels
AXW, AXH = (W_IN - L - 2 * G - R) / 3, H_IN - B - T
SPAN = 0.21                                                 # same Re-omega span in every window; holds every band
XLIM = [(0.352, 0.352 + SPAN), (0.995, 0.995 + SPAN), (1.568, 1.568 + SPAN)]
TICKS = [[0.40, 0.50], [1.05, 1.15], [1.60, 1.70]]
YLIM = (0.875, 0.0)                                         # damping increases downward

fig = plt.figure(figsize=(W_IN, H_IN))
axs = [fig.add_axes([(L + j * (AXW + G)) / W_IN, B / H_IN, AXW / W_IN, AXH / H_IN]) for j in range(3)]
for ax, xl, ticks, head in zip(axs, XLIM, TICKS, (r"$(2,2)$", r"$(4,4)$", r"$(6,6)$")):
    ax.set_xlim(*xl)
    ax.set_ylim(*YLIM)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(top=False, right=False, which="both")
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.2f}" for t in ticks])
    ax.text(0.5, 1.03, head, transform=ax.transAxes, ha="center", va="bottom", fontsize=FS + 0.4, color=DARK)
for ax in axs[1:]:
    ax.spines["left"].set_visible(False)
    ax.tick_params(left=False, labelleft=False)
axs[0].set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
axs[0].set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8"])
axs[0].set_ylabel(r"damping rate $\gamma$", labelpad=3)
fig.text((L + 1.5 * AXW + G) / W_IN, 0.035, r"${\rm Re}\,\omega$", ha="center", va="bottom",
         fontsize=mpl.rcParams["axes.labelsize"])

# break marks on the horizontal axis (figure-level artists, so they do not count as data)
for j in range(2):
    for xb in (L + (j + 1) * AXW + j * G, L + (j + 1) * (AXW + G)):
        h = 0.028
        fig.add_artist(mpl.lines.Line2D([(xb - h) / W_IN, (xb + h) / W_IN], [(B - h) / H_IN, (B + h) / H_IN],
                                        color="black", lw=0.6))

# ---------------------------------------------------------------- rungs, bands, modes, products
for ax, xl, modes, prods in zip(axs, XLIM, (I22, I44, I66), (cub, quad, cube)):
    for w in modes:
        g = -w.imag
        ax.plot([xl[0], xl[1]], [g, g], color=RUNG, lw=1.0, solid_capstyle="butt", zorder=1)
        ax.plot([w.real - SCALE * g, w.real + SCALE * g], [g, g], color=BAND, lw=5.0, solid_capstyle="butt",
                zorder=0.5)
    ax.plot(modes.real, -modes.imag, ls="none", marker="o", ms=3.8, mfc=MODE, mec=MODE, mew=0.6, zorder=3)
    ax.plot(prods.real, -prods.imag, ls="none", marker="D", ms=4.8, mfc="none", mec=PROD, mew=0.9, zorder=4)

# rung labels, shared, at the right of the last window (rung heights of the (6,6) window)
for n, w in enumerate(I66):
    axs[2].annotate(rf"$n={n}$", xy=(1.0, -w.imag), xycoords=("axes fraction", "data"), xytext=(3, 0),
                    textcoords="offset points", color=MODE, fontsize=FS, ha="left", va="center")
# one symbol per group of products
axs[0].text(cub[0].real, 0.5 * (g22[0] + g22[1]), r"$I_aI_b\bar I_c$", color=PROD, fontsize=FS,
            ha="center", va="center")
axs[1].text(quad[2].real - 0.012, -quad[2].imag + 0.065, r"$I_aI_b$", color=PROD, fontsize=FS,
            ha="left", va="center")
axs[2].text(cube[0].real, -cube[0].imag - 0.075, r"$I_0^3$", color=PROD, fontsize=FS, ha="center", va="center")
# the band, labelled once, under the widest band ((2,2,4))
axs[0].text(0.5, g22[4] + 0.075, r"$\pm0.1$ linewidth", transform=axs[0].get_yaxis_transform(), color=MODE,
            fontsize=FS, ha="center", va="center")
axs[2].text(1.0, 0.5 * (g66[3] + g66[4]), r"$\chi=0.7$", transform=axs[2].get_yaxis_transform(), color=DARK,
            fontsize=FS, ha="right", va="center")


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
problems = figcheck.check_and_save(fig, "fig1_ladder", OUTPUT)
assert not problems, problems
fig.savefig(OUTPUT / "fig1_ladder.png", dpi=600)
