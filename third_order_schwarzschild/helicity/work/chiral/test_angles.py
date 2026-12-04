import numpy as np, warnings
warnings.filterwarnings("ignore")
from second import SectorSolve
import mixed_inputs as MI
from phase_source import Grid
secs=[(2,"even"),(3,"odd")]
def cmp(S,tag,lip):
    y=1-S.sigma; out=[]
    MI.LIPS.clear()
    if lip: MI.LIPS[tag]=lip
    MI.binary.cache_clear()
    for sec in secs:
        mine=S.raw_at_nodes(sec)
        for lo,hi in ((0.05,.5),(.5,.85),(.85,.95)):
            sel=(abs(y)>lo)&(abs(y)<hi)
            if not sel.any(): continue
            ref=MI.binary_field(tag,sec[0],Grid(y[sel],lambda v:v))[0]
            out.append(f"{sec[0]}{sec[1][0]}[{lo},{hi}]:{np.max(abs(mine[sel]-ref))/np.max(abs(ref)):.1e}")
    return " ".join(out)
for ang in (80.,85.,88.,89.5):
    S=SectorSolve(("E","0"),("E","c1"),secs,angle=ang,verbose=False)
    print("0c1",ang,cmp(S,"0c1",None),flush=True)
for ang in (80.,85.,88.,89.5):
    S=SectorSolve(("E","0"),("E","c0"),secs,angle=ang,verbose=False)
    print("0c0 +",ang,"minus:",cmp(S,"0c0","minus"),flush=True)
    print("0c0 +",ang,"plus :",cmp(S,"0c0","plus"),flush=True)
