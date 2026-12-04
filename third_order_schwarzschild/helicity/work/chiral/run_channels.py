"""Helicity channels of one cubic product (e.g. 00c0) for prescriptions mean/minus/plus."""
import numpy as np, sys, json, time, warnings
warnings.filterwarnings("ignore")
import cubic as C
from cubic import Chan, Fields, helicity
name=sys.argv[1]; prescs=sys.argv[2].split(",") if len(sys.argv)>2 else ["mean"]
plus,mirror=name.split("c"); a,b=plus[0],plus[1]; m="c"+mirror
chans={}
if a==b:
    chans["EEE"]=Chan([(helicity("E",a),a),(helicity("E",a),a),(helicity("E",m),m)],True)
    for h12 in ("UU","BB"):
        for h3 in "UB":
            chans[h12+h3]=Chan([(helicity(h12[0],a),a),(helicity(h12[0],a),a),(helicity(h3,m),m)],True)
    for h3 in "UB":
        chans["UB+BU,"+h3]=Chan([(helicity("U",a),a),(helicity("B",a),a),(helicity(h3,m),m)],False)
else:
    chans["EEE"]=Chan([(helicity("E",a),a),(helicity("E",b),b),(helicity("E",m),m)],False)
    for h1 in "UB":
        for h2 in "UB":
            for h3 in "UB":
                chans[h1+h2+h3]=Chan([(helicity(h1,a),a),(helicity(h2,b),b),(helicity(h3,m),m)],False)
names=list(chans)
F=Fields(presc=prescs[0], angle=float(sys.argv[3]) if len(sys.argv)>3 else 60.)
res={}
for pr in prescs:
    F.set_presc(pr)
    t0=time.time()
    z=C.solve_channels([chans[n] for n in names],F)
    rows={}
    for n,zz in zip(names,z):
        e,o=zz["even"][0],zz["odd"][0]
        rows[n]=dict(Hm=[(e+o).real,(e+o).imag],Hp=[(e-o).real,(e-o).imag],polar=[e.real,e.imag],axial=[o.real,o.imag],
                     spread=max(zz["even"][1],zz["odd"][1]))
        print(pr,n,"H-",np.round(e+o,10),"H+",np.round(e-o,10),"spread",f"{rows[n]['spread']:.1e}",flush=True)
    tot=sum(complex(*rows[n]["Hm"]) for n in names if n!="EEE")
    print(pr,"closure sum(H-) - EEE:",abs(tot-complex(*rows["EEE"]["Hm"])),"sum",tot,flush=True)
    res[pr]=rows
    json.dump(res,open(f"../../data/chiral_{name}.json","w"),indent=1)
