import numpy as np, warnings
warnings.filterwarnings("ignore")
import cubic as C
from cubic import Chan, Fields, helicity, channel_forces
from phase_source import ring
F=Fields(presc="mean")
a,m="0","c0"
chs=[Chan([(helicity(h,a),a),(helicity(h,a),a),(helicity(h3,m),m)],True) for h,h3 in (("U","U"),("E","O"))]
for radius in (.21,.15):
    g=ring(0.,radius,72)
    raw=channel_forces(chs,F,g,10,None)
    co=np.fft.fft(raw,axis=2)/72
    for ci,nm in enumerate(("UUU","EEO")):
        for p,par in enumerate(("even","odd")):
            lau={k:co[ci,p,-k]*radius**k for k in (4,3,2,1)}
            print(radius,nm,par,{k:np.round(v,9) for k,v in lau.items()},"y0",np.round(co[ci,p,0],6))
