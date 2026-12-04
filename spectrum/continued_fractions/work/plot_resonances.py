"""Plot linewidth detunings and the independently resolved log-periodic coefficient."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"work"/".runtime"/"mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    data=ROOT/"data"
    grid=pd.read_csv(data/"named_detunings.csv")
    deep=pd.read_csv(data/"deep_named_detunings.csv")
    coeff=pd.read_csv(data/"matching_coefficients.csv").set_index("target_n")
    quad=pd.read_csv(data/"atlas_quadratic_tracks.csv")
    weights=pd.read_csv(data/"extremal_angular.csv")
    delta=weights.query("l==2 and m==2").iloc[0].delta_re
    fig,(left,right)=plt.subplots(1,2,figsize=(11.8,4.5),constrained_layout=True)
    colors=("#1b64a5","#d05b14","#258262")
    fine=np.geomspace(1e-3,1e-10,1200)
    z=np.exp(-2j*delta*np.log(fine))
    for n,color in enumerate(colors,1):
        g=grid[grid.target_n==n]
        left.loglog(g.eps,g.q,".-",ms=3.2,lw=1.4,color=color,label=f"cubic to 22{n}")
        c=coeff.loc[n]
        amp=abs((c.Re_U+1j*c.Im_U)*z+(c.Re_V+1j*c.Im_V)*z.conj())
        right.semilogx(fine,1e6*amp,lw=1.25,color=color,label=f"22{n}")
        s=deep[(deep.target_n==n)&(deep.eps<=1e-3)]
        right.semilogx(s.eps,1e6*s.abs_Delta/s.eps,"o",ms=3.7,color=color)
    q=quad[(quad.product_id==1553)&(quad.chi>=.975)]
    left.loglog(q.eps,q.q,ls="--",color=".25",lw=1.4,label="quadratic to (6,2,k=3)")
    left.set(xlabel=r"$\epsilon=\sqrt{1-\chi^2}$",ylabel=r"$|\Delta|/|\mathrm{Im}\,\omega_t|$",
             title="Detuning in target linewidths",xlim=(1.10,.0039))
    right.set(xlabel=r"$\epsilon=\sqrt{1-\chi^2}$",ylabel=r"$10^6\,|\Delta|/\epsilon$",
              title="Deep-spin cubic detunings",xlim=(1.4e-3,.7e-10))
    left.legend(frameon=False,fontsize=9); right.legend(frameon=False,fontsize=9,ncol=3)
    for ax in (left,right):
        ax.grid(alpha=.18)
    fig.savefig(data/"resonance_diagnostic.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    main()
