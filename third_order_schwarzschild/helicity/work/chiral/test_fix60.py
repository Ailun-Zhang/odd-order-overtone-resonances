import numpy as np, warnings
warnings.filterwarnings("ignore")
from second import SectorSolve
import mixed_inputs as MI
from phase_source import Grid
import taylor as T
secs=[(2,"even"),(3,"odd"),(4,"even")]
for tag,pb,lip in (("0c0",("E","c0"),"minus"),("0c0",("E","c0"),"plus"),("0c1",("E","c1"),None)):
    S60=SectorSolve(("E","0"),pb,secs,angle=60.,verbose=False)
    Sp=SectorSolve(("E","0"),pb,secs,angle=88.,verbose=False)
    Sm=SectorSolve(("E","0"),pb,secs,angle=-88.,verbose=False) if lip=="plus" else Sp
    W=S60.W; y=1-S60.sigma
    MI.LIPS.clear()
    if lip: MI.LIPS[tag]=lip
    MI.binary.cache_clear()
    for sec in secs:
        ph=T.phi_in(sec[0],sec[1],W,6000)
        target=Sm.solution[sec]["ureg"][-1]
        alpha=(target-S60.solution[sec]["ureg"][-1])/ph[0]
        fixed=S60.raw_at_nodes(sec)+alpha*T.evaluate(ph,y)
        out=[]
        for lo,hi in ((0.05,.5),(.5,.85),(.85,.95),(.95,.99)):
            sel=(abs(y)>lo)&(abs(y)<hi)
            if not sel.any(): continue
            ref=MI.binary_field(tag,sec[0],Grid(y[sel],lambda v:v))[0]
            out.append(f"[{lo},{hi}]:{np.max(abs(fixed[sel]-ref))/np.max(abs(ref)):.1e}")
        print(tag,lip,sec,"alpha",np.round(alpha,12)," ".join(out),"scri fixed-vs-88:",abs(S60.solution[sec]["ureg"][0]+alpha*T.evaluate(ph,1.0)-Sm.solution[sec]["ureg"][0]))
