import numpy as np, warnings
warnings.filterwarnings("ignore")
from second import SectorSolve
import mixed_inputs as MI
from phase_source import Grid
import taylor as T
W0=MI.FREQ["0"]+MI.FREQ["c0"]
secs=[(2,"even"),(3,"odd")]
A=SectorSolve(("E","0"),("E","c0"),secs,angle=88.,verbose=False)
B=SectorSolve(("E","0"),("E","c0"),secs,angle=-88.,verbose=False)
y=1-A.sigma
MI.LIPS.clear(); MI.LIPS["0c0"]="plus"; MI.binary.cache_clear()
for sec in secs:
    ph=T.phi_in(sec[0],sec[1],W0,6000)
    c=(B.solution[sec]["ureg"][-1]-A.solution[sec]["ureg"][-1])/ph[0]   # y=0 node (t=1); cterm vanishes at y=0? check
    print(sec,"c",c,"phi tail",abs(ph[-1]),abs(ph[1000]))
    sel=(abs(y)>.05)&(abs(y)<.97)
    pred=A.raw_at_nodes(sec)[sel]+c*T.evaluate(ph,y[sel])
    ref=MI.binary_field("0c0",sec[0],Grid(y[sel],lambda v:v))[0]
    err=abs(pred-ref)/np.max(abs(ref))
    print("  plus-lip prediction on +88 nodes vs ref: max",err.max(),"at |y|",abs(y[sel])[err.argmax()])
    # scri: other lip value vs -88 solve at sigma=0
    print("  ureg(scri) +88",A.solution[sec]["ureg"][0]," -88",B.solution[sec]["ureg"][0])
