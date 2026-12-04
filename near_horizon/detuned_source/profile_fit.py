"""Weighted least-squares fit of the equivariant source at its product frequency."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"third_order_kerr/pole_background"))
from pole_table import ROOT,records
from residue_functional import samples

def residual(chi,W,data):
    eps=np.sqrt(1-chi**2)
    u=data[:,1]+1j*data[:,2]
    mask=(data[:,7]==0)&(abs(u)>=.06)&(abs(u)<=.6)
    u=u[mask];y=u/(1-u);g=(data[:,5]+1j*data[:,6])[mask]
    weights=(data[:,8]*abs(data[:,9]+1j*data[:,10]))[mask]
    h=.5-2.050928966178j;w=h+1
    nu=2*((1+eps)*W-chi)/eps
    logP=1j*W*2*eps*y+(2-1j*nu/2)*np.log(y)+(1+2j*W+1j*nu/2)*np.log(1+y)
    f=np.exp((2-w/2-1j)*np.log(y)+(-w/2+1j)*np.log(1+y)-logP)
    amplitude=np.vdot(f,weights*g)/np.vdot(f,weights*f)
    return np.sqrt(np.sum(weights*abs(g-amplitude*f)**2)/np.sum(weights*abs(g)**2))

if __name__=="__main__":
    for chi,d in sorted(records().items()):
        p=ROOT/"sources"/f"spin{chi:g}.csv"
        if p.is_file():
            print(f"chi={chi:g}  relative rms={100*residual(chi,complex(*d['W3']),samples(p)):.3f}%")
