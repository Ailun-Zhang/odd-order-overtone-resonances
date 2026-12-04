import numpy as np, time, warnings, sys
warnings.filterwarnings("ignore")
import cubic as C
from cubic import Chan, Fields, helicity
F=Fields(presc="mean")
ch=Chan([(helicity("E","0"),"0"),(helicity("E","0"),"0"),(helicity("E","c0"),"c0")],True)
e=C.scri_endpoint(ch,F)
ref=np.load("../../data/end_00c0_ref.npz")
print("left diff",np.abs(e["even"]["left"]-ref["left"]))
z=C.solve_channels([ch],F,angle=float(sys.argv[1]) if len(sys.argv)>1 else 88.)
print("z polar",z[0]["even"],"axial",z[0]["odd"],"ref z_ours 0.13497244655581672+0.017257544633461335j")
