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
ROOT = HERE.parent
OUTPUT = ROOT / "generated" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
import pubstyle
import figcheck

pubstyle.apply(8.0)
mpl.rcParams["axes.labelsize"] = 8.5            # all text 7-8.5 pt at print size
P = pubstyle.PALETTE
MODE, PROD = P["blue"], P["vermillion"]
RUNG = "#7FB6D8"                                 # light tint of MODE for the rung lines
DARK = "#1F1F1F"
FS = 7.6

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
I44 = np.array(w44)
g22, g44 = -I22.imag, -I44.imag

CUBIC = [((0, 0, 0), 1), ((0, 0, 1), 2), ((0, 1, 0), 2), ((0, 1, 1), 3), ((1, 1, 0), 3), ((1, 1, 1), 4)]
cub = np.array([I22[a] + I22[b] - np.conj(I22[c]) for (a, b, c), _ in CUBIC])
QUAD = [(0, 0), (0, 1), (1, 1)]
quad = np.array([I22[a] + I22[b] for a, b in QUAD])

# the statements the figure makes, checked on the numbers
print(f"(2,2) rungs gamma_n = {np.round(g22, 4)}   (4,4) rungs = {np.round(g44, 4)}")
for ((a, b, c), t), w in zip(CUBIC, cub):
    gap = -w.imag - g22[t]
    d = abs(w - I22[t]) / g22[t]
    assert int(np.argmin(np.abs(-w.imag - g22))) == t
    assert abs(gap) < 0.15 * np.min(np.diff(g22))          # on the rung: within 15% of the rung spacing
    print(f"cubic I{a}+I{b}-I{c}* = {w.real:.4f} {w.imag:+.4f}i -> n = {t}: gamma - gamma_t = {gap:+.4f} "
          f"({abs(gap) / (g22[t] - g22[t - 1]):.3f} of the rung spacing), d = {d:.4f}")
for (a, b), w in zip(QUAD, quad):
    k = int(np.searchsorted(g44, -w.imag))                  # rung below which the product sits
    frac = (-w.imag - g44[k - 1]) / (g44[k] - g44[k - 1])
    assert 0.3 < frac < 0.7                                  # between rungs k-1 and k, well away from both
    dmin = min(abs(w - I44[j]) / g44[j] for j in range(4))
    print(f"quadratic I{a}+I{b} = {w.real:.4f} {w.imag:+.4f}i: between (4,4) rungs {k-1} and {k} "
          f"at fraction {frac:.2f} of the spacing, smallest d = {dmin:.3f}")

# ---------------------------------------------------------------- layout
W_IN, H_IN = pubstyle.WIDTH["aps1"], 2.25
L, G, R, B, T = 0.43, 0.20, 0.03, 0.40, 0.19                 # margins and window gap (inches)
AXW, AXH = (W_IN - L - G - R) / 2, H_IN - B - T
XSPAN = 0.158                                                # same Re-omega span in both windows
XL = (0.425, 0.425 + XSPAN)
XR = (1.030, 1.030 + XSPAN)
YLIM = (0.80, 0.0)                                           # damping increases downward

fig = plt.figure(figsize=(W_IN, H_IN))
axL = fig.add_axes([L / W_IN, B / H_IN, AXW / W_IN, AXH / H_IN])
axR = fig.add_axes([(L + AXW + G) / W_IN, B / H_IN, AXW / W_IN, AXH / H_IN])
for ax, xl in ((axL, XL), (axR, XR)):
    ax.set_xlim(*xl)
    ax.set_ylim(*YLIM)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(top=False, right=False, which="both")
axR.spines["left"].set_visible(False)
axR.tick_params(left=False, labelleft=False)
axL.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
axL.set_yticklabels(["0", "0.2", "0.4", "0.6", "0.8"])
axL.set_ylabel(r"damping rate $\gamma$", labelpad=3)
axL.set_xticks([0.45, 0.50, 0.55])
axL.set_xticklabels(["0.45", "0.50", "0.55"])
axR.set_xticks([1.05, 1.10, 1.15])
axR.set_xticklabels(["1.05", "1.10", "1.15"])
fig.text((L + AXW + G / 2) / W_IN, 0.035, r"${\rm Re}\,\omega$", ha="center", va="bottom",
         fontsize=mpl.rcParams["axes.labelsize"])

# break marks on the horizontal axis (figure-level artists, so they do not count as data)
for xb in (L + AXW, L + AXW + G):
    h = 0.028                                                # half-length of the mark (inches)
    fig.add_artist(mpl.lines.Line2D([(xb - h) / W_IN, (xb + h) / W_IN], [(B - h) / H_IN, (B + h) / H_IN],
                                    color="black", lw=0.6))

# window headers
for ax, txt in ((axL, r"$(2,2)$"), (axR, r"$(4,4)$")):
    ax.text(0.5, 1.03, txt, transform=ax.transAxes, ha="center", va="bottom", fontsize=FS + 0.4, color=DARK)

# ---------------------------------------------------------------- rungs, modes, products
LAB_DX = 0.0285                                              # room for the rung labels at the right end


def ladder(ax, xl, modes, prods):
    x_end = xl[1] - LAB_DX
    for n, w in enumerate(modes):
        ax.plot([xl[0], x_end], [-w.imag, -w.imag], color=RUNG, lw=1.0, solid_capstyle="butt", zorder=1)
        ax.text(x_end + 0.0018, -w.imag, rf"$n={n}$", color=MODE, fontsize=FS, ha="left", va="center")
    ax.plot(modes.real, -modes.imag, ls="none", marker="o", ms=3.8, mfc=MODE, mec=MODE, mew=0.6, zorder=3)
    ax.plot(prods.real, -prods.imag, ls="none", marker="D", ms=4.8, mfc="none", mec=PROD, mew=0.9, zorder=4)


ladder(axL, XL, I22, cub)
ladder(axR, XR, I44, quad)

# one word per group of products
axL.text(cub[0].real, 0.5 * (g22[0] + g22[1]), "cubic", color=PROD, fontsize=FS, ha="center", va="center")
axR.text(quad[0].real + 0.0105, -quad[0].imag, "quadratic", color=PROD, fontsize=FS, ha="left", va="center")
axR.text(XR[1], 0.775, r"$\chi=0.7$", color=DARK, fontsize=FS, ha="right", va="bottom")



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
fig.savefig(OUTPUT / "fig1_ladder.png", dpi=600)
