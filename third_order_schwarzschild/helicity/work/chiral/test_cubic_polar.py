import numpy as np, time, warnings, sys
warnings.filterwarnings("ignore")
sys.path.insert(0,"..")
import cubic as C
from cubic import Chan, Fields, helicity, channel_forces
from phase_source import Grid
from multidomain import MultiDomain
from sample import BOUNDS
import mixed_inputs as MI
from compute_channel import raw_source
F=Fields(presc="mean")
ch=Chan([(helicity("E","0"),"0"),(helicity("E","0"),"0"),(helicity("E","c0"),"c0")],True)
t0=time.time()
e=C.scri_endpoint(ch,F)
ref=np.load("../../data/end_00c0_ref.npz")
print("scri even: coeff",e["even"]["coeff"],"\n ref coeff",ref["coeff"])
print(" D",e["even"]["D"],"ref",ref["D"]," |left-ref| first 6",np.abs(e["even"]["left"][:6]-ref["left"][:6]))
print(" odd output: coeff",e["odd"]["coeff"],"left[:3]",e["odd"]["left"][:3],"pole",e["odd"]["scri_pole"],"even pole",e["even"]["scri_pole"])
h=C.horizon_values([ch],F,10)[0]
print("horizon k",h[0]["k"],"ref",ref["k"]," |right-ref|[:6]",np.abs(h[0]["right"][:6]-ref["right"][:6]),"odd k",h[1]["k"],"odd right0",h[1]["right"][0])
print("endpoint time",round(time.time()-t0,1))
g=MultiDomain(angle=88.,degree=16,boundaries=BOUNDS)
mode=MI.Channel("00c0")
phase=np.exp(2j*np.pi*np.arange(24)/24); modes=np.fft.fftfreq(24,d=1/24)
for i in (30,60,100):
    y0=1-g.sigma[i]; rad=.27*min(abs(y0),abs(1-y0),1-abs(y0)); t=rad*phase
    gr=Grid(y0+t,lambda v,t=t: np.fft.ifft(np.fft.fft(v)*modes)/t)
    mine=channel_forces([ch],F,gr,10,i).mean(axis=2)[0]
    old=raw_source(mode,gr,10).mean()
    print("node",i,"y0",np.round(y0,4),"mine",mine[0],"old",old,"rel",abs(mine[0]-old)/abs(old),"odd",abs(mine[1]))
