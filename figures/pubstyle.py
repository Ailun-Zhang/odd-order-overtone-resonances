"""Publication style for the horizon-resonance paper.

Widths follow the journal decided at gate G1 (see JOURNAL_SPECS.md). Defaults:
APS (PRL/PRD) single column 3.375 in (8.6 cm), double column 7.0 in (17.8 cm);
JHEP text width 5.95 in (151.2 mm = 0.72 x A4 width, jheppub). Fonts are sized for print:
axis labels 9 pt, tick labels 8 pt, panel letters 9 pt bold, legend 7.5-8 pt.
"""
import matplotlib as mpl

WIDTH = {"aps1": 3.375, "aps2": 7.0, "jhep": 5.95, "jhep_half": 2.9}

# Colour-blind-safe palette (Okabe-Ito), ordered for common use.
PALETTE = {
    "blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73",
    "purple": "#CC79A7", "orange": "#E69F00", "sky": "#56B4E9",
    "yellow": "#F0E442", "black": "#000000", "grey": "#7F7F7F",
}


def apply(base_size=8.0):
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIX Two Text", "STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_size,
        "axes.labelsize": base_size + 1,
        "axes.titlesize": base_size + 1,
        "xtick.labelsize": base_size,
        "ytick.labelsize": base_size,
        "legend.fontsize": base_size - 0.5,
        "legend.frameon": False,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.1,
        "lines.markersize": 3.5,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.minor.size": 1.7, "ytick.minor.size": 1.7,
        "savefig.dpi": 600, "figure.dpi": 150,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": True, "axes.spines.right": True,
    })


def panel_label(ax, letter, x=-0.16, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=mpl.rcParams["font.size"] + 1,
            fontweight="bold", va="bottom", ha="left")
