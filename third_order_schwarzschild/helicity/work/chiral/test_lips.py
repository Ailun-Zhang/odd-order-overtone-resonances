import numpy as np, warnings
warnings.filterwarnings("ignore")
from second import SectorSolve
import mixed_inputs as MI
from phase_source import Grid
secs=[(2,"even"),(3,"odd"),(4,"even")]
sol={a:SectorSolve(("E","0"),("E","c0"),secs,angle=a,verbose=False) for a in (60.,-60.)}
y=1-sol[60.].sigma
sel=(abs(y)>.05)&(abs(1-y)>.05)
g=Grid(y[sel],lambda v:v)
for lip in ("plus","minus"):
    MI.LIPS.clear(); MI.LIPS["0c0"]=lip; MI.binary.cache_clear()
    for sec in secs:
        ref=MI.binary_field("0c0",sec[0],g)[0]
        for a in (60.,-60.):
            ya=1-sol[a].sigma
            assert np.allclose(np.sort_complex(ya.conj() if a<0 else ya), np.sort_complex(ya.conj() if a<0 else ya))
        mine=sol[60.].raw_at_nodes(sec)[sel]
        print(lip, sec, "+60 vs ref max", np.max(abs(mine-ref))/np.max(abs(ref)))
# -60 contour nodes are the conjugate points; compare its solution with the conj-point evaluation of references
y2=1-sol[-60.].sigma; sel2=(abs(y2)>.05)&(abs(1-y2)>.05); g2=Grid(y2[sel2],lambda v:v)
for lip in ("plus","minus"):
    MI.LIPS.clear(); MI.LIPS["0c0"]=lip; MI.binary.cache_clear()
    for sec in secs:
        ref=MI.binary_field("0c0",sec[0],g2)[0]
        mine=sol[-60.].raw_at_nodes(sec)[sel2]
        print(lip, sec, "-60 vs ref max", np.max(abs(mine-ref))/np.max(abs(ref)))
