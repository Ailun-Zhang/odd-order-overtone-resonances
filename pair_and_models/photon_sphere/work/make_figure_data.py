"""Combine the measured scalar data with independent, absolute WKB predictions.

Run from any directory after the production scan and the independent Leaver
check. Use --update-report to regenerate the numerical tables in parity_tables.md.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eikonal_laws import constants


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MEASURES = {"R1": "R1_abs", "R0": "R0_abs", "ratio": "ratio_abs",
            "z": "z_split_abs", "detuning": "Delta_abs"}
WINDOWS = [(2, 16), (16, 512), (64, 256), (64, 512), (128, 512), (256, 512)]


def read_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    dest = DATA / name
    with dest.with_suffix(".writing").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    dest.with_suffix(".writing").replace(dest)


def zval(row, name):
    return complex(float(row[name+"_re"]), float(row[name+"_im"]))


def merge_predictions():
    other = {}
    for name in ("independent_leaver.csv", "independent_leaver_high.csv"):
        for row in read_csv(name):
            other[float(row["chi"]), int(row["ell_m"])] = row
    output = []
    cols = ("R1", "R0", "ratio", "z_split", "Delta", "regular", "physical")
    for row in read_csv("numeric_residues.csv"):
        a, ell, L = float(row["chi"]), int(row["ell"]), float(row["L"])
        k = constants(a)
        values = {n: zval(row, n) for n in cols}
        assert abs(values["ratio"]-values["R1"]/values["R0"]) < 1.e-13
        assert abs(values["z_split"]-values["R1"]/values["Delta"]) < 1.e-12
        assert abs(values["physical"]-values["z_split"]-values["regular"]) < 1.e-8*abs(values["physical"])
        f = abs(values["z_split"])/(abs(values["regular"])+abs(values["z_split"]))
        assert abs(f-float(row["pole_fraction"])) < 1.e-14
        out = dict(chi=a, ell=ell, m=ell, L=L)
        for n in cols:
            for component in ("re", "im", "abs"):
                out[n+"_"+component] = float(row[n+"_"+component])
        out.update(pole_fraction=f,
                   R1_abs_WKB=float(k["R1"])/np.sqrt(L),
                   R0_abs_WKB=float(k["R0"])/np.sqrt(L),
                   ratio_abs_WKB=float(k["ratio"]), z_split_abs_WKB=float(k["z"])*np.sqrt(L),
                   Delta_re_WKB=float(k["delta_re"])/L, Delta_im_WKB=float(k["delta_im"])/L**2)
        # delta_re_WKB carries the leading contribution to |Delta|. Keeping the
        # imaginary coefficient separate avoids implying a next-order modulus.
        alternate = other.get((a, ell))
        for key, alt in (("R1", "R1"), ("R0", "R0"), ("physical", "z_direct")):
            out["independent_"+key+"_complex_rel_diff"] = (
                abs(values[key]-zval(alternate, alt))/abs(values[key]) if alternate else "")
        output.append(out)
    return output


def power_fits(rows):
    fits = []
    for a in sorted({row["chi"] for row in rows}):
        for low, high in WINDOWS:
            sel = [row for row in rows if row["chi"] == a and low <= row["ell"] <= high]
            L = np.array([row["L"] for row in sel])
            out = dict(chi=a, ell_min=low, ell_max=high, points=len(sel))
            for name, col in MEASURES.items():
                y = np.array([row[col] for row in sel])
                slope, intercept = np.polyfit(np.log(L), np.log(y), 1)
                residual = np.log(y) - (intercept + slope*np.log(L))
                out[name+"_exponent"] = slope
                out[name+"_amplitude"] = np.exp(intercept)
                out[name+"_max_relative_deviation"] = np.max(np.abs(np.expm1(residual)))
            fits.append(out)
    return fits


def figure(rows):
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                         "axes.formatter.use_mathtext":True, "savefig.facecolor":"white"})
    fig, axs = plt.subplots(2, 2, figsize=(9.1, 6.35), sharex=True)
    metrics = [("R1_abs", r"First overtone  $|R_1|$"),
               ("R0_abs", r"Fundamental reference  $|R_0|$"),
               ("ratio_abs", r"Residue ratio  $|R_1/R_0|$"),
               ("z_split_abs", r"Split amplitude  $|R_1/\Delta|$")]
    for ax, (col, title) in zip(axs.ravel(), metrics):
        for a, color, marker in ((0., "#17648a", "o"), (.7, "#aa4e23", "^")):
            sel = [r for r in rows if r["chi"] == a]
            L = [r["L"] for r in sel]
            ax.plot(L, [r[col+"_WKB"] for r in sel], color=color, lw=1.45, ls="--")
            ax.plot(L, [r[col] for r in sel], ls="none", marker=marker, markersize=4.0,
                    color=color, mfc="white", mew=1, label=rf"$\chi={a:g}$")
        ax.set(xscale="log", title=title)
        if col != "ratio_abs":
            ax.set_yscale("log")
        ax.grid(which="major", lw=.45, alpha=.38)
    for ax in axs[1]:
        ax.set_xlabel(r"$L=\ell+1/2$")
    handles, labels = axs[0,0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=".25", ls="--", lw=1.45))
    fig.legend(handles, labels+["Leading WKB"], ncol=3, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94), h_pad=1.7, w_pad=2.5)
    fig.savefig(DATA/"eikonal_parity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def report_tables(rows, fits):
    lines = []
    for a in sorted({row["chi"] for row in rows}):
        lines.extend([rf"### \(\chi={a:g}\)", "",
                      r"| \(\ell=m\) | \(L\) | \(\lvert R_1\rvert\) | \(\lvert R_0\rvert\) | "
                      r"\(\lvert R_1/R_0\rvert\) | \(\lvert\Delta\rvert\) | \(\lvert R_1/\Delta\rvert\) | \(F\) (%) |",
                      "|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for r in rows:
            if r["chi"] == a:
                lines.append(f"| {r['ell']} | {r['L']:g} | {r['R1_abs']:.7g} | {r['R0_abs']:.7g} | "
                             f"{r['ratio_abs']:.7f} | {r['Delta_abs']:.6g} | {r['z_split_abs']:.7g} | "
                             f"{r['pole_fraction']*100:.5f} |")
        lines.append("")
    lines.extend(["### Fitted powers", "",
                  r"Each slope is an unweighted least-squares fit of \(\log|X|\) to \(p\log L+\log A\) "
                  r"on all computed points in the indicated inclusive window. Moving the lower endpoint "
                  "tests finite-multipole bias. The fits share data and their variation measures a systematic effect.",
                  "", r"| \(\chi\) | \(\ell\) range | Points | \(p_{R_1}\) | \(p_{R_0}\) | "
                  r"\(p_{R_1/R_0}\) | \(p_z\) | \(p_{\lvert\Delta\rvert}\) |",
                  "|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for r in fits:
        lines.append(f"| {r['chi']:g} | {r['ell_min']}–{r['ell_max']} | {r['points']} | "
                     + " | ".join(f"{r[k+'_exponent']:+.6f}" for k in MEASURES) + " |")
    lines.extend(["| WKB | asymptotic | | −0.5 | −0.5 | 0 | +0.5 | −1 |", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-report", action="store_true")
    args = parser.parse_args()
    rows = merge_predictions()
    fits = power_fits(rows)
    write_csv("parity_scaling.csv", rows)
    write_csv("power_fits.csv", fits)
    figure(rows)
    if args.update_report:
        path = ROOT / "parity_tables.md"
        old = path.read_text(encoding="utf-8")
        start, stop = "<!-- BEGIN NUMERICAL TABLES -->", "<!-- END NUMERICAL TABLES -->"
        if old.count(start) != 1 or old.count(stop) != 1:
            raise ValueError("parity_tables.md needs one pair of numerical table markers")
        before = old[:old.index(start)+len(start)]
        after = old[old.index(stop):]
        path.write_text(before+"\n\n"+report_tables(rows, fits)+"\n"+after, encoding="utf-8")


if __name__ == "__main__":
    main()
