"""Rule A with a lip weight w (0=minus, 1=plus, .5=mean) on the on-axis neutral fields; best real w per product."""
import json, csv, numpy as np
D="../../data/"
ky={r[0]:complex(float(r[2]),float(r[3])) for r in csv.reader(open(D+"ky_fig3_z22.csv")) if len(r)>3 and r[1]=="0.00"}
c=lambda v: complex(*v)
drop={"00c0":["BBU","UB+BU,U"],"01c0":["BUU","BBU"],"01c1":["UBU","BBU"],"11c1":["BBU","UB+BU,U"]}
for name,dr in drop.items():
    try: res=json.load(open(D+f"chiral_{name}.json"))
    except Exception: continue
    if not all(p in res for p in ("minus","plus")): 
        print(name,"lips missing"); continue
    val={p:c(res[p]["EEE"]["Hm"])-sum((c(res[p][k]["Hm"]) for k in dr),0j) for p in ("minus","plus")}
    full={p:c(res[p]["EEE"]["Hm"]) for p in ("minus","plus")}
    zk=ky[name]
    d=val["plus"]-val["minus"]; w=((zk-val["minus"])*np.conj(d)).real/abs(d)**2
    best=val["minus"]+w*d
    print(f"{name}: ruleA minus {abs(val['minus']-zk):.2e} plus {abs(val['plus']-zk):.2e} mean {abs((val['minus']+val['plus'])/2-zk):.2e} | best w={w:.3f} resid {abs(best-zk):.2e} | full-sum lip jump {abs(full['plus']-full['minus']):.2e}")
