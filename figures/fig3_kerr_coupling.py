"""Figure 3. Kerr coupling from the stored numerical records."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullFormatter
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = ROOT / "generated" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)
if not (ROOT / "pair_and_models/pair/data/ky_fig3_z22.csv").is_file():
    raise SystemExit("Figure 3 needs the published comparison curve. Run python fetch_data.py comparison, then python pair_and_models/pair/work/digitize/extract.py.")
sys.path.insert(0, str(HERE))
import pubstyle
import figcheck

pubstyle.apply(8.0)
mpl.rcParams["axes.labelsize"] = 8.5
mpl.rcParams["xtick.minor.width"] = mpl.rcParams["ytick.minor.width"] = 0.6
P = pubstyle.PALETTE
C_Z, C_REF, C_LAB = P["blue"], "#8A8A8A", "#5F5F5F"
FS = 7.6
S = 1e3                                   # the drive is plotted in units of 1e-3


def X(chi):
    """Position on the spin axis."""
    return -np.log10(1.0 - np.asarray(chi, dtype=float))


# ---------------------------------------------------------------- data
pts = pd.read_csv((ROOT / "couplings/mixed.csv" if "--latest" in sys.argv else HERE / "mixed_points_quoted.csv"), comment="#")
z = pts["z_re"].to_numpy() + 1j * pts["z_im"].to_numpy()
red = pts["red_re"].to_numpy() + 1j * pts["red_im"].to_numpy()
chi_p = pts["chi"].to_numpy()
chi_top = chi_p.max()
assert np.all(np.diff(chi_p) > 0)

tr = pd.read_csv(ROOT / "pair_and_models/pair" / "data" / "qnm_22_tracks.csv")
hi = pd.read_csv(HERE / "qnm_22_highspin_0.9975.csv")    # the same solver continued above spin 0.95
tr = pd.concat([tr, hi[hi["chi"] > 0.95 + 1e-9]], ignore_index=True)
w = {n: tr[tr["n"] == n].sort_values("chi") for n in (0, 1)}
chi_q = w[0]["chi"].to_numpy()
w0 = w[0]["omega_re"].to_numpy() + 1j * w[0]["omega_im"].to_numpy()
w1 = w[1]["omega_re"].to_numpy() + 1j * w[1]["omega_im"].to_numpy()
assert np.allclose(chi_q, w[1]["chi"].to_numpy()) and np.all(np.diff(chi_q) > 0) and chi_q.max() >= chi_top - 1e-9
delta = 2 * w0 - np.conj(w0) - w1
d_re, d_im = PchipInterpolator(X(chi_q), delta.real), PchipInterpolator(X(chi_q), delta.imag)


def delta_at(chi):
    return d_re(X(chi)) + 1j * d_im(X(chi))


ky = pd.read_csv(ROOT / "pair_and_models/pair/data/ky_fig3_z22.csv")
ky = ky[ky["channel"] == "00c0"].sort_values("chi")
chi_k = ky["chi"].to_numpy()
z_k = np.abs(ky["z_re"].to_numpy() + 1j * ky["z_im"].to_numpy())

d_p = delta_at(chi_p)
K = np.abs(z * d_p)
K_red = np.abs(red * d_p)
K_k = z_k * np.abs(delta_at(chi_k))
i_max, i_min = int(np.argmax(K)), int(np.argmin(K))
print("spins", " ".join(f"{c:g}" for c in chi_p))
print("|z|", np.round(np.abs(z), 4))
print("10^3 |Delta z|", np.round(S * K, 3))
print("arg(-i Delta z) deg", np.round(np.degrees(np.angle(-1j * d_p * z)), 1))
print(f"drive: maximum {S * K[i_max]:.3f}e-3 at spin {chi_p[i_max]:g}, minimum {S * K[i_min]:.3f}e-3 at spin {chi_p[i_min]:g}; "
      f"max/min = {K[i_max] / K[i_min]:.2f}; value at 0.8 / minimum = {K[np.argmin(np.abs(chi_p - 0.8))] / K[i_min]:.2f}; "
      f"last = {S * K[-1]:.3f}e-3")
print("range of the drive for spins <= 0.8:", np.round(S * K[chi_p <= 0.8 + 1e-9].min(), 3), np.round(S * K[chi_p <= 0.8 + 1e-9].max(), 3))
print("ratio complete/reduced:", np.round(np.abs(z) / np.abs(red), 3))
for c, r in zip(chi_p, red):
    j = np.argmin(np.abs(chi_k - c))
    if abs(chi_k[j] - c) < 1e-9 and np.isfinite(r.real):
        print(f"  chi = {c}: |reduced|/|earlier| - 1 = {abs(r) / z_k[j] - 1:+.1e}")

x_f = np.linspace(X(0.0), X(chi_top), 1200)
drive_curve = np.exp(PchipInterpolator(X(chi_p), np.log(K))(x_f))
z_curve = np.exp(PchipInterpolator(X(chi_p), np.log(np.abs(z)))(x_f))
has_red = np.isfinite(red.real) & (chi_p <= chi_k.max() + 1e-9)

# ---------------------------------------------------------------- figure
W_IN, H_IN = pubstyle.WIDTH["aps1"], 2.45
fig, ax = plt.subplots(figsize=(W_IN, H_IN))
fig.subplots_adjust(left=0.118, right=0.975, top=0.97, bottom=0.170)
tick_chi = [0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99] + ([0.995] if chi_top > 0.99 + 1e-9 else [])
ax.set_xlim(-0.06, X(chi_top) + 0.08)
ax.set_ylim(0, 5.6)

ax.plot(X(chi_k), S * K_k, color=C_REF, lw=1.3, zorder=3)
ax.plot(X(chi_p[has_red]), S * K_red[has_red], ls="none", marker="o", ms=3.6, mfc="white", mec=C_Z, mew=0.8, zorder=5)
ax.plot(x_f, S * drive_curve, color=C_Z, lw=1.0, zorder=4)
ax.plot(X(chi_p), S * K, ls="none", marker="o", ms=3.6, mfc=C_Z, mec=C_Z, mew=0.8, zorder=6)

ax.set_xlabel(r"spin $\chi$")
ax.set_ylabel(r"drive $|\Delta z|$ ($10^{-3}$)")
ax.yaxis.set_major_locator(FixedLocator([0, 1, 2, 3, 4, 5]))
ax.yaxis.set_minor_locator(FixedLocator(np.arange(0.5, 5.6, 1.0)))
ax.set_xticks(X(tick_chi))
ax.set_xticklabels([f"{c:g}" for c in tick_chi])
ax.xaxis.set_minor_locator(FixedLocator(X([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.85, 0.96, 0.97])))
ax.text(X(0.0) - 0.02, 5.13, "complete calculation", color=C_Z, fontsize=FS, ha="left", va="bottom")
ax.text(X(0.0) - 0.02, 1.72, "mirror pair omitted", color=C_LAB, fontsize=FS, ha="left", va="top")

# inset: the coupling itself on a logarithmic scale, same spin axis
FI = 6.4
axi = ax.inset_axes([0.615, 0.505, 0.375, 0.465])
axi.set_yscale("log")
axi.set_xlim(*ax.get_xlim())
axi.set_ylim(0.07, 14.0)
axi.plot(X(chi_k), z_k, color=C_REF, lw=1.0, zorder=3)
axi.plot(x_f, z_curve, color=C_Z, lw=0.9, zorder=4)
axi.plot(X(chi_p), np.abs(z), ls="none", marker="o", ms=1.9, mfc=C_Z, mec=C_Z, mew=0.4, zorder=5)
axi.set_xticks(X([0, 0.9, 0.99]))
axi.set_xticklabels(["0", "0.9", "0.99"])
axi.xaxis.set_minor_locator(FixedLocator(X([0.5, 0.8, 0.95, 0.98, 0.995])))
axi.yaxis.set_major_locator(FixedLocator([0.1, 1.0, 10.0]))
axi.set_yticklabels([r"$0.1$", r"$1$", r"$10$"])
axi.yaxis.set_minor_locator(FixedLocator([0.2, 0.5, 2, 5]))
axi.yaxis.set_minor_formatter(NullFormatter())
axi.tick_params(axis="both", which="major", labelsize=FI, length=2.6, width=0.6, pad=2)
axi.tick_params(axis="both", which="minor", length=1.5, width=0.5)
for sp in axi.spines.values():
    sp.set_linewidth(0.6)
axi.text(0.06, 0.93, r"coupling $|z|$", transform=axi.transAxes, fontsize=FI + 0.4, ha="left", va="top")

problems = figcheck.check_and_save(fig, "fig3_kerr_coupling", OUTPUT)
fig.savefig(OUTPUT / "fig3_kerr_coupling.png", dpi=600)
print("problems:", problems)
