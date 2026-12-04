"""Measure powers with deterministic fit-window and numerical sensitivities.
OLS standard errors describe log-linear residuals, not stochastic uncertainty.
Both negative-imaginary-axis boundary values are retained in the raw files.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from parent import HERE,np
from scipy.stats import linregress
import csv
from collections import defaultdict

def read(p):
    with p.open(encoding="utf-8-sig") as f: return list(csv.DictReader(f))

def main():
    g=defaultdict(dict); scri=defaultdict(dict)
    lipmax=defaultdict(float); residual=0.; tail=defaultdict(float); spread=defaultdict(float)
    for p in HERE.glob("neutral_[0-3]_*.csv"):
        grid=int(p.name.split("_")[1])
        for row in read(p):
            e=float(row["eps"]); l=int(row["L"]); r=float(row["r"])
            k=grid,l,r
            v=complex(float(row["re"]),float(row["im"]))
            if float(row["angle"])>0:
                g[k][e]=v
                if row.get("scri_re"):
                    a=complex(float(row["scri_re"]),float(row["scri_im"]))
                    scri[grid,l][e]=-2*a/(2*float(row["gamma"]))**2
                    spread[grid,l]=max(spread[grid,l],float(row["scri_spread"])/abs(a))
            else:
                lipmax[grid]=max(lipmax[grid],abs(v-g[k][e]))
            residual=max(residual,float(row["linear_backerr"]))
            tail[grid]=max(tail[grid],float(row["tail_rel"]))
    charges={float(v["eps"]):v for v in read(HERE/"charges.csv")}
    q={e:float(v["Q_M"]) for e,v in charges.items()}
    def fit(data,emax,emin):
        es=sorted(e for e in data if emin*(1-1e-8)<=e<=emax*(1+1e-8))
        res=linregress(np.log(es),np.log(abs(np.array([data[e] for e in es]))))
        return res.slope,res.stderr
    with (HERE/"fits.csv").open("w",newline="") as f:
        out=csv.writer(f);out.writerow("field grid L r emin emax power descriptive_se".split())
        for field,arr in (("radial",g),("scri",{(j,l,0.):v for (j,l),v in scri.items()}),
                          ("mass",{(3,0,0.):q})):
            for k,data in sorted(arr.items()):
                for emin,emax in ((.0001,.01),(.0001,.001),(.00001,.001),(.00001,.0001)):
                    if min(data)>emin*1.01: continue
                    out.writerow((field,*k,emin,emax,*fit(data,emax,emin)))
    with (HERE/"summary.out").open("w") as f:
        def show(*args): print(*args,file=f)
        for e in sorted(q,reverse=True):
            show("e, R2,R4 (outer single-connection bulk join at sqrt(e)), e M, e H2,e H4",e,
                g[2,2,2.][e],g[2,4,2.][e],e*q[e],*(e*scri[3,l][e] for l in (2,4)))
        for l in (2,4):
            for grid in (2,3):
                show("fits 2 decades, 1 decade small, 2 decades small; grid,L",grid,l,
                     *(fit(g[grid,l,2.],emax,emin) for emin,emax in
                                     ((1e-4,.01),(1e-5,1e-4),(1e-5,.001))))
            for a,b in ((0,3),(1,2),(2,3)):
                common=set(g[a,l,2.])&set(g[b,l,2.])
                show("max grid displacement r=2",a,b,l,max(abs(g[a,l,2.][e]-g[b,l,2.][e]) for e in common))
            for r in (1.6,2.,3.):
                show("small-decade fitted power, bulk, L,r",l,r,fit(g[2,l,r],1e-4,1e-5))
            show("scri and null flux prediction at e=1e-5",l,1e-5*scri[3,l][1e-5],
                 charges[1e-5]["pred_epsH%d"%l],fit(scri[3,l],1e-4,1e-5))
        show("mass powers",fit(q,.01,.0001),fit(q,.0001,.00001))
        show("max fixed-radius lip displacement",dict(lipmax),"max relative tail errors",dict(tail))
        show("max scri extraction relative degree change",dict(spread),"max backward error",residual)
        if (HERE/"static_green.csv").exists():
            for row in read(HERE/"static_green.csv"):
                if row["n"]!="18": continue
                l=int(row["L"]);r=float(row["r"]);v=complex(float(row["re"]),float(row["im"]))
                show("static vs finite e=1e-5 abs difference",l,r,v,abs(v-g[3,l,r][1e-5]))
        for label,power in [("recoil",-2),("detuning/kappa",2)]:
            show("expected kinematic sideband powers",label,power)

if __name__=="__main__": main()
