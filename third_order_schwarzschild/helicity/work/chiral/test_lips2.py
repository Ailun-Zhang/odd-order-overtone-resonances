import numpy as np, warnings, json
warnings.filterwarnings("ignore")
from second import SectorSolve
import mixed_inputs as MI
from phase_source import Grid
from solve_quadratic import complex_pair
secs=[(2,"even"),(3,"odd"),(4,"even")]
for a,lip in ((60.,"minus"),(-60.,"plus")):
    S=SectorSolve(("E","0"),("E","c0"),secs,angle=a,verbose=False)
    y=1-S.sigma
    MI.LIPS.clear(); MI.LIPS["0c0"]=lip; MI.binary.cache_clear()
    for sec in secs:
        mine=S.raw_at_nodes(sec)
        for lo,hi in ((0.05,.5),(.5,.8),(.8,.9),(.9,.95)):
            sel=(abs(y)>lo)&(abs(y)<hi)
            ref=MI.binary_field("0c0",sec[0],Grid(y[sel],lambda v:v))[0]
            print(a,lip,sec,(lo,hi),"rel",np.max(abs(mine[sel]-ref))/np.max(abs(ref)))
        # scri value of regular part vs reference endpoint (binary endpoint is the regulated master/6 at scri)
        c,_,end,strain=MI.binary("0c0",sec[0])
        print("   ureg(scri)",S.solution[sec]["ureg"][0],"ref endpoint",end,"ref strain",strain)
