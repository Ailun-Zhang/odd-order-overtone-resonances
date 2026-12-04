"""Check the reconstructed binary Einstein equations and the cubic Bianchi identities."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
from compute_channel import Channel, DATA, projections, raw_source
from phase_source import interval
from verify import bianchi


def check(mode,r0):
    y=1-2/r0
    span=min(.075,y/4,(1-y)/4)
    g=interval(y-span,y+span,24)
    center=12
    rows=[]

    def measure(r,u,weights,pure,full,q,dq):
        w=mode.freq(mode.KC)
        _,bi=bianchi(r0,2,w,{k:z[center] for k,z in q.items()},
                     {k:z[center] for k,z in dq.items()})
        for key,ell,m in mode.sectors():
            source=projections(r,u,weights,-pure[key],ell,m)
            residual=projections(r,u,weights,full[key],ell,m)
            active=(("Qtt","Qtr","Qrr","Qb") if ell==0 else ("Pt","Pr") if ell==1
                    else ("Pt","Pr","P") if ell%2 else ("Qtt","Qtr","Qrr","Qt","Qr","Qb","Qsharp"))
            scale=max(abs(source[k][center]) for k in active)
            err=max(abs(residual[k][center]) for k in active)/scale
            rows.append(dict(r=r0,pair=mode.pairs[key][2],ell=ell,m=m,
                             relative_binary_einstein=err,relative_cubic_bianchi=bi))
    raw_source(mode,g,10,measure)
    return rows


if __name__=="__main__":
    for name in sys.argv[1:] or ("11c0","01c1","11c1"):
        mode=Channel(name)
        rows=[row for r in (3.25,4.,6.5) for row in check(mode,r)]
        with (DATA/f"fields_{name}.csv").open("w",newline="") as stream:
            w=csv.DictWriter(stream,list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(name,"sectors",len(mode.K2),len(list(mode.sectors())),
              "max binary Einstein",max(row["relative_binary_einstein"] for row in rows),
              "max cubic Bianchi",max(row["relative_cubic_bianchi"] for row in rows))
