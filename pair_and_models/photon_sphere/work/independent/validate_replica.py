'Summarize solver refinements, scalar_kerr benchmarks, angular checks and tail slopes.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import os
from pathlib import Path
from types import SimpleNamespace

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"

import mpmath as mp
import numpy as np
from forced_leaver import ForcedLeaver, residue
from kerr_scalar import angular, angular_basis

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"data"


def load(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def table(suffix=""):
    return {(float(r["chi"]),int(r["ell_m"])):r
            for r in load(DATA/("independent_leaver"+suffix+".csv"))}


def column(r,key):
    return complex(float(r[key+"_re"]),float(r[key+"_im"]))


def write(name,rows):
    with (DATA/name).open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def binary64(a,m,r):
    w0,w1 = column(r,"omega0"),column(r,"omega1")
    _,b = angular(m,a*w0)
    _,_,h,mu,weights = angular_basis(m,len(b))
    s = b@h
    cubic = weights*s*abs(s)**2
    q = SimpleNamespace(poles=[w0,w1],a=a,m=m,proj0=h@cubic,
                        proj2=h@(mu**2*cubic))
    recurrence=ForcedLeaver(q,420)
    d=2*w0-w0.conjugate()
    return {"R0":residue(recurrence,w0),"R1":residue(recurrence,w1),
            "z_direct":recurrence.z(d)}


def main():
    coarse,fine,refined,high=[table(s) for s in ("_coarse","","_refined","_high")]
    all_rows={**coarse,**fine,**refined,**high}
    results=[]
    def residual(label,k,what,new,old,relative=True):
        diff=abs(new-old)
        if relative:
            diff/=abs(new)
        results.append(dict(comparison=label,chi=k[0],ell_m=k[1],quantity=what,
                            difference="abs_diff/abs(finer)" if relative else "abs_diff",
                            value=diff))
    for label,new,old in [("420_vs_300",fine,coarse),("720_vs_420",refined,fine),
                          ("900_vs_720",high,refined)]:
        for k in sorted(new.keys()&old.keys()):
            for col in ("omega0","omega1","Delta","R0","R1","zpole","z_direct"):
                residual(label,k,col,column(new[k],col),column(old[k],col))
            residual(label,k,"pole_fraction",float(new[k]["pole_fraction"]),
                     float(old[k]["pole_fraction"]),False)
    for a in (0.,.7):
        for m in (2,12,32,48,64,96):
            k=(a,m)
            for col,value in binary64(a,m,all_rows[k]).items():
                residual("MP_vs_forced_Leaver_binary64",k,col,column(all_rows[k],col),value)
    for row in load((_RELEASE_ROOT / 'pair_and_models/scalar_kerr')/"data"/"neighboring_poles.csv"):
        a=float(row["a"]);m=int(row["m"]);n=int(row["n"])
        k=(a,m)
        if k in all_rows and n in (0,1):
            col="R"+str(n)
            residual("MP_vs_scalar_line_fit",k,col,column(all_rows[k],col),column(row,"residue"))
    mp.mp.dps=60
    for (a,m),r in sorted(all_rows.items()):
        if a: continue
        size=int(r["angular_size"])
        _,_,h,_,weights = angular_basis(m,size)
        direct=np.dot(weights,h[0]**4)
        exact=mp.beta(mp.mpf(".5"),2*m+1)/(2*mp.pi*mp.beta(mp.mpf(".5"),m+1)**2)
        residual("exact_vs_quadrature",(a,m),"C0",float(exact),direct)
    write("independent_validation.csv",results)
    fits=[]
    for a in (0.,.7):
        for ell_min in (8,16,32,64,128):
            rr=[r for (spin,m),r in sorted(all_rows.items()) if spin==a and m>=ell_min]
            x=np.log([float(r["L"]) for r in rr])
            for col in ("R1_abs","R0_abs","ratio_abs","zpole_abs","Delta_abs"):
                y=np.log([float(r[col]) for r in rr])
                p,b=np.polyfit(x,y,1)
                fits.append(dict(chi=a,ell_min=ell_min,ell_max=256,points=len(rr),
                                 quantity=col,loglog_slope=p,prefactor=np.exp(b),
                                 max_abs_log_residual=np.max(np.abs(y-p*x-b))))
    write("independent_fits.csv",fits)
    for label in sorted({r["comparison"] for r in results}):
        rows=[r for r in results if r["comparison"]==label]
        print(label)
        for col in sorted({r["quantity"] for r in rows}):
            v=max((r["value"],r["ell_m"],r["chi"]) for r in rows if r["quantity"]==col)
            print(f"  {col:13s} {v[0]:.6g} at ell={v[1]}, chi={v[2]}")


if __name__=="__main__":
    main()
