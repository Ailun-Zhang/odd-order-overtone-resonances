import numpy as np, warnings, pickle, time
warnings.filterwarnings("ignore")
import cubic as C
from cubic import Chan, Fields, helicity, channel_forces
from phase_source import Grid
from multidomain import MultiDomain
from sample import BOUNDS
F=Fields(presc="mean")
a,m="0","c0"
chs=[Chan([(helicity("E",a),a),(helicity("E",a),a),(helicity("E",m),m)],True),
     Chan([(helicity("U",a),a),(helicity("U",a),a),(helicity("U",m),m)],True)]
for k in [("E0","E0"),("E0","Ec0"),("E0","O0"),("O0","O0"),("E0","Oc0"),("Ec0","O0"),("O0","Oc0")]:
    F.get(k)
g=MultiDomain(angle=60.,degree=16,boundaries=BOUNDS)
s=g.sigma; y=1-s
mask=(abs(s)>=.016)&(abs(1-s)>=.11)
phase=np.exp(2j*np.pi*np.arange(24)/24); modes=np.fft.fftfreq(24,d=1/24)
for i in np.flatnonzero(mask)[::3]:
    y0=y[i]; rad=.27*min(abs(y0),abs(1-y0),1-abs(y0)); t=rad*phase
    gr=Grid(y0+t,lambda v,t=t: np.fft.ifft(np.fft.fft(v)*modes)/t)
    v=channel_forces(chs,F,gr,10,i).mean(axis=2)
    # per pair-field max metric magnitude on ring
    u=np.polynomial.legendre.leggauss(10)[0]
    mx={k:max(np.max(abs(x)) for x in F.get(k).metric_on_ring(gr,u,i)) for k in [("E0","Oc0"),("O0","Oc0"),("O0","O0")]}
    print(i,np.round(y0,3),"EEE",np.round(v[0,0],6),"UUU",np.round(v[1],4),{k:f"{x:.1e}" for k,x in mx.items()},flush=True)
