import numpy as np, warnings, sys
warnings.filterwarnings("ignore")
from second import SectorSolve
import mixed_inputs as MI
from phase_source import Grid
secs=[(2,"even"),(3,"odd"),(4,"even")]
S=SectorSolve(("E","0"),("E","c1"),secs,angle=60.,verbose=True)
y=1-S.sigma
for sec in secs:
    mine=S.raw_at_nodes(sec)
    for lo,hi in ((0.05,.5),(.5,.8),(.8,.95)):
        sel=(abs(y)>lo)&(abs(y)<hi)
        ref=MI.binary_field("0c1",sec[0],Grid(y[sel],lambda v:v))[0]
        print("0c1",sec,(lo,hi),"rel",np.max(abs(mine[sel]-ref))/np.max(abs(ref)))
# on-axis convergence study: conjugation symmetry at scri between +-angle
for deg,pts,ang,angle in ((16,24,10,60.),(22,24,10,60.),(16,32,14,60.),(16,24,10,45.),(16,24,10,75.)):
    A=SectorSolve(("E","0"),("E","c0"),[(2,"even"),(3,"odd")],angle=angle,degree=deg,angular=ang,points=pts,verbose=False)
    B=SectorSolve(("E","0"),("E","c0"),[(2,"even"),(3,"odd")],angle=-angle,degree=deg,angular=ang,points=pts,verbose=False)
    for sec in [(2,"even"),(3,"odd")]:
        a=A.solution[sec]["ureg"][0]; b=B.solution[sec]["ureg"][0]
        print("onaxis",deg,pts,ang,angle,sec,"u+(scri)",a,"conj-asym",abs(a-np.conj(b)),"u(horizon)",A.solution[sec]["ureg"][-1],B.solution[sec]["ureg"][-1])
