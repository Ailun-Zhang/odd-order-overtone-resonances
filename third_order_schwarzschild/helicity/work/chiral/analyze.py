
import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import json, csv, sys, numpy as np
D=str(_RELEASE_ROOT / 'third_order_schwarzschild/helicity/data/') + "/"
ky={r[0]:complex(float(r[2]),float(r[3])) for r in csv.reader(open(D+"ky_fig3_z22.csv")) if len(r)>3 and r[1]=="0.00"}
def c(v): return complex(*v)
for name in sys.argv[1:]:
    res=json.load(open(D+f"chiral_{name}.json"))
    for pr,rows in res.items():
        Hm={k:c(v["Hm"]) for k,v in rows.items()}; Hp={k:c(v["Hp"]) for k,v in rows.items()}
        z=Hm["EEE"]; zk=ky[name]
        print(f"== {name} [{pr}]  z_ours={z:.9f}  z_KY={zk:.9f}  delta=z_KY-z={zk-z:.9f}")
        for k in Hm:
            print(f"   {k:9s} H-={Hm[k]:+.9f}  H+={Hp[k]:+.9f}  spread={rows[k]['spread']:.1e}")
        if "BBB" in Hm:
            ub=[k for k in Hm if k.startswith("UB+BU")]
            rules={"ours":z,"drop BBB":z-Hm["BBB"],"UB once":z-sum(Hm[k] for k in ub)/2,
                   "drop BBB + UB once":z-Hm["BBB"]-sum(Hm[k] for k in ub)/2}
        else:
            rules={"ours":z,"drop BBB":z-Hm["BBB"] if "BBB" in Hm else z}
        for nm,v in rules.items():
            print(f"   rule {nm:22s} z={v:.9f}  |z-z_KY|/|z_KY|={abs(v-zk)/abs(zk):.2e}")
