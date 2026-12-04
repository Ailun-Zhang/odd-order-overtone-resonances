"""Build comparison and figure data from computed outputs. KY enters only as an external datum."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"


def read(path):
    with path.open(encoding="utf-8",newline="") as h:
        return list(csv.DictReader(h))


def save(name,rows):
    with (DATA/name).open("w",encoding="utf-8",newline="") as h:
        keys=list(dict.fromkeys(k for row in rows for k in row))
        writer=csv.DictWriter(h, keys);writer.writeheader();writer.writerows(rows)


def zn(row,key):
    return complex(float(row[key+"_re"]),float(row[key+"_im"]))


def pair(name,z):
    return {name+"_re":z.real,name+"_im":z.imag}


def comparison(label,ours,other,origin,status):
    return dict(quantity=label,**pair("calculation",ours),**pair("external",other),
                abs_complex_difference=abs(ours-other),relative_to_external=abs((ours-other)/other),
                external_source=origin,interpretation=status)


def main():
    source=read(DATA/"resolvent_physical_transfer_fine63.csv")[1]
    zc=zn(source,"z_physical"); w=zn(source,"drive"); w1=zn(source,"omega_pole")
    delta=w-w1; R=zn(source,"algebraic_R"); P=R/delta; B=zc-P
    ky=next(a for a in read((_RELEASE_ROOT / 'pair_and_models/pair/data/ky_fig3_z22.csv'))
            if a["channel"]=="00c0" and float(a["chi"])==0)
    zky=zn(ky,"z")
    rows=[comparison("22 mixed cubic strain",zc,zky,"Khera & Yang Fig. 3, chi=0, 00c0",
                     "unresolved external discrepancy"),
          comparison("effective K at physical detuning",-1j*delta*zc,-1j*delta*zky,
                     "derived from Khera & Yang Fig. 3 with the same detuning","one-frequency observable")]
    for row in read(DATA/"quadratic_reference_comparison.csv"):
        rows.append(comparison("quadratic strain "+row["l"]+row["m"],zn(row,"computed"),
                               zn(row,"reference"),row["reference"],row["comparison"]))
    check=read(DATA/"cubic_same_sign_validation.csv")[-1]
    rows.append(comparison("66 same-sign cubic strain",complex(float(check["re"]),float(check["im"])),
               zn(check,"ref"),"Chen & Xie Table II, EEE to E","external cubic control"))
    save("comparison.csv",rows)
    scans=read(DATA/"resolvent_physical_scan_fine63.csv")
    save("frequency_scan.csv",[dict(overtone=int(a["overtone_n"]),sample=a["sample"],
               **pair("omega",zn(a,"omega")),**pair("q",zn(a,"q")),
               **pair("z",zn(a,"z_strain")),**pair("qz",zn(a,"qz_strain")),
               **pair("z_fit",zn(a,"line_fit")),**pair("z_reg_fit",zn(a,"regular_fit")),
               contour_angle_deg=a["contour_angle_deg"],regular_degree=7,window_fraction=.24)
               for a in scans])
    fits=read(DATA/"resolvent_physical_fit_fine63.csv")
    coeffs=[]
    for n in range(3):
        diameter=[a for a in scans if a["overtone_n"]==str(n) and a["sample"]=="diameter"]
        q=np.array([zn(a,"q") for a in diameter])
        ray=q[np.argmax(q.real)]
        bg=np.array([zn(a,"regular_fit") for a in diameter])
        c=np.polynomial.chebyshev.chebfit((q/ray).real,bg,7)
        model=next(a for a in fits if int(a["overtone_n"])==n and a["regular_degree"]=="7"
                   and float(a["window_fraction"])==.24)
        for j,v in enumerate(c):
            coeffs.append(dict(overtone=n,degree_index=j,**pair("B_chebyshev",v),
                               **pair("ray",ray),**pair("pole",zn(model,"pole")),
                               **pair("line_residue",zn(model,"line_R"))))
        assert np.max(abs(np.polynomial.chebyshev.chebval(q/ray,c)-bg))<1e-10
        if n==1:
            print("regular value at first overtone",np.polynomial.chebyshev.chebval(0,c))
    save("regular_fit_coefficients.csv",coeffs)
    line=[a for a in scans if a["overtone_n"]=="1" and a["sample"]=="diameter"]
    vals=np.array([zn(a,"qz_strain") for a in line])*1000
    x=np.array([(zn(a,"q")/delta).real for a in line])
    fit=np.array([zn(a,"line_fit")*zn(a,"q") for a in line])*1000
    # The graphics interpolate the saved polynomial at a dense set of display coordinates.
    axis=np.linspace(min(x),max(x),281)
    curve=np.polynomial.Chebyshev.fit(x,fit,8)(axis)
    fig,axs=plt.subplots(1,2,figsize=(10.6,4.25),layout="constrained")
    fig.set_facecolor("white")
    blue,orange,teal,ink="#245588","#ad4d15","#08796e","#222827"
    ax=axs[0]
    for y,yy,c,label in [(vals.real,curve.real,blue,"Real"),(vals.imag,curve.imag,orange,"Imaginary")]:
        ax.plot(axis,yy,c=c,lw=1.65,label=label+" fit")
        ax.scatter(x,y,c="white",edgecolor=c,s=20,zorder=3,linewidth=.9)
    for xx,v,m in [(0,R,"D"),(1,delta*zc,"*")]:
        for vv,c in [(v.real,blue),(v.imag,orange)]:
            ax.scatter(xx,1000*vv,marker=m,c=c,edgecolor="white",lw=.4,
                       s=75 if m=="*" else 34,zorder=4)
    ax.axvline(0,c="#a2a7a6",lw=.7,ls=":")
    ax.axvline(1,c="#a2a7a6",lw=.7,ls=":")
    ax.set_xlabel(r"Position on scan line   $(\Omega-\omega_1)/\Delta$")
    ax.set_ylabel(r"$10^3\,(\Omega-\omega_1)\,z(\Omega)$")
    ax.set_title("First-overtone frequency scan",loc="left",fontweight="bold",fontsize=12)
    ax.legend(loc="best",ncol=2,fontsize=8,frameon=False)
    ax=axs[1]
    ax.axhline(0,color="#9ca5a3",lw=.7);ax.axvline(0,color="#9ca5a3",lw=.7)
    for start,end,color in [(0j,P,blue),(P,zc,orange)]:
        ax.annotate("",xy=(end.real,end.imag),xytext=(start.real,start.imag),
                    arrowprops=dict(arrowstyle="-|>",color=color,linewidth=2.1,mutation_scale=14))
    ax.scatter(zc.real,zc.imag,s=52,color=teal,zorder=3)
    ax.scatter(zky.real,zky.imag,marker="x",s=63,linewidth=1.8,color=ink,zorder=3)
    handles=[Line2D([0],[0],color=blue,lw=2,label=r"Pole $R_1/\Delta$"),
             Line2D([0],[0],color=orange,lw=2,label=r"Regular part $B_c$"),
             Line2D([0],[0],color=teal,ls="None",marker="o",label="Calculated total"),
             Line2D([0],[0],color=ink,ls="None",marker="x",label="Khera & Yang")]
    ax.legend(handles=handles,fontsize=8,frameon=False,ncol=2,loc="upper left")
    ax.set(xlim=(-.018,.22),ylim=(-.145,.075),xlabel="Real strain coupling",ylabel="Imaginary strain coupling")
    ax.set_aspect("equal",adjustable="box")
    ax.set_title("Cubic response at the physical drive",loc="left",fontweight="bold",fontsize=12)
    for a in axs:
        a.spines[["right","top"]].set_visible(False)
    fig.savefig(DATA/"frequency_scan.png",dpi=210)
    plt.close(fig)
    print("detuning",delta,"K",-1j*delta*zc,"KY K",-1j*delta*zky,"pole abs",abs(P),
          "regular abs",abs(B),"complex delta",zc-zky,"relative",abs((zc-zky)/zky))
    print("data counts",len(rows),len(scans))


if __name__=="__main__":
    main()
