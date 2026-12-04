"""Rebuild the scan and near-extremal comparison panels from the delivered CSVs."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"work"/"scans"))
from run_scans import PoleFit, readc


def read(name):
    with (ROOT/name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def draw():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    physical = [r for r in read("data/physical_response.csv") if r["m"]=="2"]
    target = next(r for r in physical if float(r["a"])==.99)
    raw = read(target["samples_csv"])
    rows = [r for r in raw if r["sample"]=="diameter" and r["n"]=="1"]
    q = np.array([readc(r,"q") for r in rows])
    z = np.array([readc(r,"z") for r in rows])
    spacing = float(rows[0]["nearest_pole_spacing"])
    fit = PoleFit(q,z,q[-1])
    offset = np.linspace(-1,1,240)*q[-1]
    ph = next(r for r in raw if r["sample"]=="physical")
    delta,zc = readc(ph,"q"), readc(ph,"z")
    projection = lambda dq: (dq*np.conj(q[-1])/abs(q[-1])).real/spacing
    fig, (left,right) = plt.subplots(1,2,figsize=(10.4,3.7),layout="constrained")
    colors = ("#194e74","#a04a22")
    for comp, label, color in [(np.real,"Real",colors[0]), (np.imag,"Imaginary",colors[1])]:
        left.plot(projection(offset),1e3*comp(fit.residue+offset*fit.regular(offset)),color=color,
                  lw=1.3,label=label)
        left.scatter(projection(q),1e3*comp(q*z),s=15,facecolor="white",edgecolor=color,zorder=3)
        left.scatter(projection(delta),1e3*comp(delta*zc),marker="*",s=85,color=color,zorder=4)
    left.axvline(0,color=".55",lw=.65)
    left.set(xlabel="Drive offset along detuning / pole spacing",
             ylabel=r"$10^3\,(\Omega-\omega_1)z(\Omega)$",title=r"Frequency scan at $\chi=0.99$")
    left.legend(frameon=False,fontsize=9)
    cycle = read("data/matched_l2m2_cycle.csv")
    delta_h = float(next(r["delta_weight"] for r in read("data/near_extremal_residues.csv") if r["m"]=="2"))
    phase = np.array([float(r["phase_minus_2delta_log_d"]) for r in cycle])
    limit = np.array([float(r["Kres_abs"]) for r in cycle])
    eps = np.geomspace(1e-10,.18,1200)
    right.plot(eps,np.interp(-2*delta_h*np.log(2*eps),phase,limit,period=2*np.pi),color=colors[1],
               lw=1.35,label="Leading matched law")
    deep = [r for r in read("data/deep_residue_scaling.csv") if r["m"]=="2"]
    pairs = [(float(r["epsilon"]),float(r["abs_residue"])) for r in physical]
    pairs.extend((float(r["epsilon"]),float(r["abs_Kpole"])) for r in deep)
    x,y = np.transpose(pairs)
    right.scatter(x,y,s=16,color=colors[0],edgecolor="white",linewidth=.35,label="Full Kerr")
    right.set(xscale="log",yscale="log",xlim=(1.7,6e-11),xlabel=r"$\epsilon=\sqrt{1-\chi^2}$",
              ylabel=r"$|R_1|$",title=r"First-overtone residue, $\ell=m=2$")
    right.legend(frameon=False,fontsize=9)
    for ax in [left,right]:
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(ROOT/"data"/"kerr_residue.png",dpi=168)
    plt.close(fig)


if __name__ == "__main__":
    with TemporaryDirectory(dir=ROOT/"work",prefix="plot-cache-") as cache:
        os.environ["MPLCONFIGDIR"]=cache
        draw()
