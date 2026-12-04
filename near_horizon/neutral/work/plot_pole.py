"""Plot the two exact, mouth-normalized transfer functions near the first overtone."""
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


root = Path(__file__).resolve().parents[1]
out = root / "data"
delta = 2.05092896617799
e = 3.0
p = 0.5 - 1j*delta
a = p - 1j*e
offset = np.geomspace(1e-6, 0.3, 145)
s = offset - 1
# Evaluate the pole-removed expressions directly at small offsets.
clock = -p/(2*s)
contact = -offset/(2*a*s)

with (out/"jt_pole_test.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["s_plus_1", "s", "clock_removed_re", "clock_removed_im",
                     "clock_removed_abs", "matter_removed_re", "matter_removed_im",
                     "matter_removed_abs"])
    writer.writerows(zip(offset, s, clock.real, clock.imag, abs(clock),
                         contact.real, contact.imag, abs(contact)))

with TemporaryDirectory(dir=root/"work") as config:
    os.environ["MPLCONFIGDIR"] = config
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.3, 3.85), layout="constrained")
    ax.loglog(offset, abs(clock), color="#185B70", label="Clock mass perturbation", lw=2.5)
    ax.loglog(offset, abs(contact), color="#A44D29", label="Covariant matter force", lw=2.5)
    ax.set(xlabel=r"Drive offset $s+1$",
           ylabel=r"Mouth response times drive offset  $|(s+1)T(s)|$",
           xlim=(8e-7, 0.42), ylim=(5e-8, 4))
    ax.tick_params(labelsize=10)
    ax.grid(which="major", alpha=0.19, lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    ax.annotate(r"$|p|/2=1.05550$", (2.1e-6, abs(p)/2),
                xytext=(0, 6), textcoords="offset points", color="#185B70")
    fig.savefig(out/"jt_pole_test.png", dpi=185)
    plt.close(fig)
