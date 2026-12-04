"""Exchange through the self-conjugate reflected-mode pair (B+,U-) in 00c0 (or 00c1 control), by zeroing that pair field."""
import numpy as np, sys, json, warnings
warnings.filterwarnings("ignore")
import cubic as C
from cubic import Chan, Fields, helicity
name=sys.argv[1]; presc=sys.argv[2] if len(sys.argv)>2 else "mean"
a=name[0]; m="c"+name.split("c")[1]
S=lambda h,l:(helicity(h,l),l)
chans={"BBU":Chan([S("B",a),S("B",a),S("U",m)],True),
       "BBU-noBU":Chan([S("B",a),S("B",a),S("U",m)],True,w2={(1,1):0.}),
       "UB+BU,U":Chan([S("U",a),S("B",a),S("U",m)],False),
       "UB+BU,U-noBU":Chan([S("U",a),S("B",a),S("U",m)],False,w2={(0,1,1):0.}),
       "UUB":Chan([S("U",a),S("U",a),S("B",m)],True),
       "UUB-noUB":Chan([S("U",a),S("U",a),S("B",m)],True,w2={(1,1):0.}),
       "UB+BU,B":Chan([S("U",a),S("B",a),S("B",m)],False),
       "UB+BU,B-noUB":Chan([S("U",a),S("B",a),S("B",m)],False,w2={(1,0,1):0.})}
F=Fields(presc=presc)
z=C.solve_channels(list(chans.values()),F)
out={}
for n,zz in zip(chans,z):
    h=zz["even"][0]+zz["odd"][0]; out[n]=[h.real,h.imag]
    print(presc,n,"H-",np.round(h,10),flush=True)
xBU=complex(*out["BBU"])-complex(*out["BBU-noBU"])+complex(*out["UB+BU,U"])-complex(*out["UB+BU,U-noBU"])
xUB=complex(*out["UUB"])-complex(*out["UUB-noUB"])+complex(*out["UB+BU,B"])-complex(*out["UB+BU,B-noUB"])
print(presc,"exchange through (B+,U-) summed over channels:",np.round(xBU,10))
print(presc,"exchange through (U+,B-) summed over channels:",np.round(xUB,10))
json.dump(out,open(f"../../data/decomp_selfconj_{name}_{presc}.json","w"),indent=1)
