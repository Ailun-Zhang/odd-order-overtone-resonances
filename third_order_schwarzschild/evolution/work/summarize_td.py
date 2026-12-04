"""Build the delivery CSV and plot from measured full-cascade strain fits."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA=Path(__file__).resolve().parents[1]/"data"
FULL=("full_cascade_fits","full_crossgrid64","full_crossgrid80","full_high",
      "full_template96","full_template80","full_template112")
OBS="causal_cascade_wave_real112source.npz"
TEMPLATE="causal_cascade_wave_real96.npz"
FD=.134972+.017258j
KY=.073204+.012453j


def stats(label,df,center):
    z=(df.z_re+1j*df.z_im).to_numpy()
    return dict(variation=label,n=len(z),median_re=np.median(z.real),median_im=np.median(z.imag),
                min_re=z.real.min(),max_re=z.real.max(),min_im=z.imag.min(),max_im=z.imag.max(),
                max_complex_excursion=np.max(abs(z-center)))


def main():
    allfits=pd.concat([pd.read_csv(DATA/f"{name}.csv") for name in FULL],ignore_index=True)
    fits=allfits[(allfits.model=="free_exchange_amplitudes")&allfits.waveform.str.contains("_real")]
    mainrows=fits[(fits.waveform==OBS)&(fits.templates==TEMPLATE)&
                  (fits["filter"]=="ridge")&(fits.degree==16)].copy()
    pick=mainrows.start_M.between(8,16)
    means=mainrows.loc[pick,["z_re","z_im"]].median()
    z=complex(means.z_re,means.z_im)
    sub=fits[fits.start_M.between(8,16)]
    low=sub[sub["filter"]=="ridge"]
    extended=sub[(sub["filter"]=="ridge")|(sub.degree==12)]
    stress=sub[sub.degree==14]
    source_checks=pd.read_csv(DATA/"real_source_refinement_fits.csv")
    source_checks=source_checks[source_checks.degree==12]
    summary=[stats("primary_15_windows",mainrows[pick],z),stats("low_gain_all_grids",low,z),
             stats("low_gain_and_degree12_all_grids",extended,z),
             stats("projected_real_lower_models_and_source_meshes",source_checks,z),
             stats("high_gain_degree14_stress",stress,z)]
    pd.DataFrame(summary).to_csv(DATA/"measurement_summary.csv",index=False)
    mainrows["selected"]=pick
    mainrows["fit_end_M"]=mainrows.start_M+mainrows.span_M
    mainrows["last_strain_sample_M"]=mainrows.fit_end_M+mainrows.degree*mainrows.lag_M
    mainrows["wave_N"]=112
    mainrows["template_N"]=96
    for key,group in mainrows.groupby(["start_M","span_M"]):
        band=fits[(fits.start_M==key[0])&(fits.span_M==key[1])&
                  ((fits["filter"]=="ridge")|(fits.degree==12))]
        for part in ("re","im"):
            for name in ("min","max"):
                mainrows.loc[group.index,f"grid_filter_{part}_{name}"]=getattr(band["z_"+part],name)()
    cols=["selected","start_M","span_M","fit_end_M","last_strain_sample_M","wave_N","template_N",
          "parent_re","parent_im","C_re","C_im","z_re","z_im","grid_filter_re_min",
          "grid_filter_re_max","grid_filter_im_min","grid_filter_im_max","rel_residual","condition",
          "rank","ncol","filter","degree","lag_M"]+[f"exchange{k}_{p}" for k in (44,20,30,40) for p in ("re","im")]
    mainrows.sort_values(["start_M","span_M"])[cols].to_csv(DATA/"fits_vs_start.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(9.8,4),layout="constrained")
    for ax,part,fd,ky in zip(axes,("re","im"),(FD.real,FD.imag),(KY.real,KY.imag)):
        column="z_"+part
        span=extended.groupby("start_M")[column].agg(["min","max"])
        panel=mainrows[pick].groupby("start_M")[column].agg(["min","median","max"])
        ax.fill_between(span.index,span["min"],span["max"],color="#d6e5ef",label="Grid and filter envelope")
        ax.errorbar(panel.index,panel["median"],yerr=[panel["median"]-panel["min"],
                    panel["max"]-panel["median"]],fmt="o-",capsize=3,color="#114a66",
                    label="Time fit and window range")
        ax.axhline(fd,color="#1d7160",ls="--",lw=1.5,label="Earlier frequency-domain value")
        ax.axhline(ky,color="#ac4d27",ls=":",lw=2,label="Khera–Yang, Fig. 3")
        ax.set(xlabel="Fit start time  $u_0/M$",ylabel=("Real" if part=="re" else "Imaginary")+" part of $z$",
               xticks=panel.index)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
    axes[0].legend(fontsize=8,loc="center left",frameon=False)
    fig.savefig(DATA/"fit_windows.png",dpi=180)
    plt.close(fig)
    print(f"z={z!r}, distance_FD={abs(z-FD):.8f}, distance_KY={abs(z-KY):.8f}")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__=="__main__":main()
