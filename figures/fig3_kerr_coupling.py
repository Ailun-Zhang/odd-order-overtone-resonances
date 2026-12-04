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
P = pubstyle.PALETTE
C_Z, C_REF, DARK = P["blue"], "#8A8A8A", "#1F1F1F"
FS = 7.6

# ---------------------------------------------------------------- data
pts = pd.read_csv((ROOT / "couplings/mixed.csv" if "--latest" in sys.argv else HERE / "mixed_points_quoted.csv"), comment="#")
z = pts["z_re"].to_numpy() + 1j * pts["z_im"].to_numpy()
red = pts["red_re"].to_numpy() + 1j * pts["red_im"].to_numpy()
chi_p = pts["chi"].to_numpy()

tr = pd.read_csv(ROOT / "pair_and_models/pair" / "data" / "qnm_22_tracks.csv")
w = {n: tr[tr["n"] == n].sort_values("chi") for n in (0, 1)}
chi_q = w[0]["chi"].to_numpy()
w0 = w[0]["omega_re"].to_numpy() + 1j * w[0]["omega_im"].to_numpy()
w1 = w[1]["omega_re"].to_numpy() + 1j * w[1]["omega_im"].to_numpy()
assert np.allclose(chi_q, w[1]["chi"].to_numpy())
delta = 2 * w0 - np.conj(w0) - w1
absdelta = np.abs(delta)


def delta_at(c):
    j = np.argmin(np.abs(chi_q - c))
    if not chi_q[0] <= c <= chi_q[-1]:
        raise ValueError("Spin outside the tracked QNM grid")
    return np.interp(c, chi_q, delta)


d_p = np.array([delta_at(c) for c in chi_p])
drive = np.abs(z * d_p)
K = np.exp(np.mean(np.log(drive)))
print("spins", chi_p, "\n|z|", np.round(np.abs(z), 4), "\n|Delta z| x 1e3", np.round(1e3 * drive, 3),
      f"\nK = {K:.4e}; |z|/(K/|Delta|) =", np.round(np.abs(z) * np.abs(d_p) / K, 3))
print("ratio complete/reduced:", np.round(np.abs(z) / np.abs(red), 3))

if not (ROOT / "pair_and_models/pair/data/ky_fig3_z22.csv").is_file():
    raise SystemExit("Figure 3 needs the published comparison curve. Run python fetch_data.py comparison, then python pair_and_models/pair/work/digitize/extract.py.")
ky = pd.read_csv(ROOT / "pair_and_models/pair/data/ky_fig3_z22.csv")
ky = ky[ky["channel"] == "00c0"].sort_values("chi")
chi_k = ky["chi"].to_numpy()
z_k = np.abs(ky["z_re"].to_numpy() + 1j * ky["z_im"].to_numpy())
for c, r in zip(chi_p, red):
    j = np.argmin(np.abs(chi_k - c))
    if abs(chi_k[j] - c) < 1e-9 and np.isfinite(r.real):
        print(f"  chi = {c}: |reduced|/|earlier| - 1 = {abs(r) / z_k[j] - 1:+.1e}")

# ---------------------------------------------------------------- figure
W_IN, H_IN = pubstyle.WIDTH["aps1"], 2.35
fig, ax = plt.subplots(figsize=(W_IN, H_IN))
fig.subplots_adjust(left=0.150, right=0.975, top=0.97, bottom=0.175)
ax.set_yscale("log")
ax.set_xlim(-0.03, 0.985)
ax.set_ylim(0.055, 3.6)

sel = chi_q <= 0.95
ax.plot(chi_q[sel], K / absdelta[sel], color=C_Z, lw=1.0, zorder=2)
ax.plot(chi_k, z_k, color=C_REF, lw=1.3, zorder=3)
has_red = np.isfinite(red.real)
ax.plot(chi_p[has_red], np.abs(red)[has_red], ls="none", marker="o", ms=4.4, mfc="white", mec=C_Z, mew=0.9, zorder=5)
final = pts["status"].to_numpy() == "final"
ax.plot(chi_p[final], np.abs(z)[final], ls="none", marker="o", ms=4.8, mfc=C_Z, mec=C_Z, mew=0.9, zorder=6)
ax.plot(chi_p[~final], np.abs(z)[~final], ls="none", marker="o", ms=4.8, mfc=C_Z, mec=C_Z, mew=0.9, zorder=6)

ax.set_xlabel(r"spin $\chi$")
ax.set_ylabel(r"coupling $|z|$")
ax.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.5, 1.0, 2.0]))
ax.yaxis.set_minor_locator(FixedLocator([0.06, 0.07, 0.08, 0.09, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9, 3.0]))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_yticklabels([r"$0.1$", r"$0.2$", r"$0.5$", r"$1$", r"$2$"])
ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
ax.xaxis.set_minor_locator(FixedLocator(np.arange(0.1, 1.0, 0.2)))

ax.text(0.30, 0.345, "complete", color=C_Z, fontsize=FS, ha="center", va="bottom")
ax.text(0.53, 0.128, "earlier values", color="#5F5F5F", fontsize=FS, ha="center", va="top")
ax.text(0.865, 1.55, r"$K/|\Delta|$", color=C_Z, fontsize=FS, ha="right", va="bottom")

ins = ax.inset_axes([0.105, 0.615, 0.40, 0.345])
ins.plot(chi_p, 1e3 * drive, ls="none", marker="o", ms=3.4, mfc=C_Z, mec=C_Z, mew=0.8, zorder=5)
ins.axhline(1e3 * K, color=C_Z, lw=1.0, zorder=2)
ins.set_xlim(-0.06, 1.0)
ins.set_ylim(0, 6.4)
ins.set_xticks([0, 0.5, 1.0])
ins.set_xticklabels(["0", "0.5", "1"])
ins.set_yticks([0, 2, 4, 6])
ins.tick_params(labelsize=7.0, length=2.2, width=0.6)
ins.tick_params(which="minor", length=0)
ins.text(0.5, 0.13, "drive " + r"$10^3|\Delta z|$", transform=ins.transAxes, fontsize=FS, ha="center", va="bottom")
for sp in ins.spines.values():
    sp.set_linewidth(0.6)
problems = figcheck.check_and_save(fig, "fig3_kerr_coupling", OUTPUT)
fig.savefig(OUTPUT / "fig3_kerr_coupling.png", dpi=600)
print("problems:", problems)
