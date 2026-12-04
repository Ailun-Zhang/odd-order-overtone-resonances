import json, csv, itertools, os, numpy as np
D="../../data/"
ky={r[0]:complex(float(r[2]),float(r[3])) for r in csv.reader(open(D+"ky_fig3_z22.csv")) if len(r)>3 and r[1]=="0.00"}
c=lambda v: complex(*v)
for name in ("00c0","01c0","01c1","11c1","00c1"):
    f=D+f"chiral_{name}.json"
    if not os.path.exists(f): continue
    res=json.load(open(f))
    for pr,r in res.items():
        z=c(r["EEE"]["Hm"]); zk=ky[name]
        names=[k for k in r if k!="EEE"]
        best=[]
        for n in range(len(names)+1):
            for sub in itertools.combinations(names,n):
                v=z-sum((c(r[k]["Hm"]) for k in sub),0j)
                best.append((abs(v-zk),sub))
        best.sort(key=lambda t:t[0])
        print(name,pr,"|delta|",f"{abs(zk-z):.2e}"," best:",[(f"{e:.1e}",s) for e,s in best[:4]])
