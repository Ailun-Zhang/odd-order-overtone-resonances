import json, csv, numpy as np
D="../../data/"
ky={r[0]:complex(float(r[2]),float(r[3])) for r in csv.reader(open(D+"ky_fig3_z22.csv")) if len(r)>3 and r[1]=="0.00"}
c=lambda v: complex(*v)
drop={"00c0":["BBU","UB+BU,U"],"01c0":["BUU","BBU"],"00c1":[],"01c1":["UBU","BBU"],"11c1":["BBU","UB+BU,U"]}
import os
for name in [n for n in ("00c0","01c0","00c1","01c1","11c1") if os.path.exists(D+f"chiral_{n}.json")]:
    rows=json.load(open(D+f"chiral_{name}.json"))
    for pr,r in rows.items():
        z=c(r["EEE"]["Hm"]); zk=ky[name]
        dropped=sum((c(r[k]["Hm"]) for k in drop[name]),0j)
        pol=sum((c(r[k]["polar"]) for k in drop[name]),0j); ax=sum((c(r[k]["axial"]) for k in drop[name]),0j)
        pred=z-dropped
        res=zk-pred
        print(f"{name} [{pr}] z={z:.9f} KY={zk:.9f} delta={zk-z:.9f} dropped={dropped:.9f} (polar {pol:.7f}, axial {ax:.7f})")
        print(f"      ruleA={pred:.9f}  KY-ruleA={res:.3e}  |res|/|KY|={abs(res)/abs(zk):.2e}  res/axial={res/ax if ax!=0 else 0:.3e}")
