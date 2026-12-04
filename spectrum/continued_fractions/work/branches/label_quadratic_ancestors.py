"""Count Schwarzschild positive-frequency roots bracketing the quadratic ancestors."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv,sys,math
import numpy as np
from angular_check import ROOT
sys.path.insert(0,str(ROOT/'work/solver'))
from leaver import solve


def schwarz_roots(l,nmax):
    roots=[]
    for n in range(nmax+1):
        if n<4:
            row=np.genfromtxt(ROOT/f'data/qnm_{l}0{n}.csv',delimiter=',',names=True)[0]
            w=row['Re']+1j*row['Im']
        else:
            w,_=solve(l,0,n,0,2*roots[-1]-roots[-2],A_guess=l*(l+1)-2,N=1600,rinv=n)
        roots.append(w)
    return np.array(roots)


def determinant_phase(l,w,N):
    # Continuants of the three-term recurrence with Nollert's closure on
    # row N. Positive real rescaling prevents overflow and preserves phase.
    A=l*(l+1)-2
    c0=3-4j*w; c1=-4+16j*w; c2=1-8j*w
    c3=32*w*w+8j*w+1-A; c4=-1-16*w*w
    prev=np.ones_like(w)
    curr=c3.copy()
    for j in range(1,N+1):
        ap=j*(j-1+c0)
        b=j*(-2*j+c1+2)+c3
        g=j*(j+c2-3)+c4-c2+2
        if j==N:
            tail=1-np.sqrt(-4j*w)/math.sqrt(N)+(-2.75-4j*w)/N
            b+=((j+1)*(j+c0))*tail
        nxt=b*curr-ap*g*prev
        norm=np.maximum(abs(nxt),abs(curr))
        prev,curr=curr/norm,nxt/norm
    return np.angle(curr)


def count_box(l,lo,hi,ylo,N,steps):
    corners=np.array([lo+1j*ylo,hi+1j*ylo,hi+.035j,lo+.035j,lo+1j*ylo])
    z=np.concatenate([np.linspace(a,b,steps,endpoint=False) for a,b in zip(corners[:-1],corners[1:])]+[corners[:1]])
    phase=np.unwrap(determinant_phase(l,z,N))
    return int(round((phase[-1]-phase[0])/(2*np.pi))),float(np.max(abs(np.diff(phase))))


if __name__=='__main__':
    dest=ROOT/'data/quadratic_ancestor_counts.csv'
    with dest.open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['l','near_horizon_k','schwarzschild_n','Re','Im','Re_lo','Re_hi',
                      'Im_lo','Im_hi','depth','steps_per_edge','winding','max_phase_step'])
        for l,k,n in [(3,0,4),(3,2,7),(6,3,12)]:
            W=schwarz_roots(l,n+1)
            lower=(W[n].imag+W[n+1].imag)/2
            for lo,hi,depth,steps in [(.20,2.25,600,320),(.15,2.6,1200,640)]:
                count,mx=count_box(l,lo,hi,lower,depth,steps)
                print(l,k,n,count,mx)
                if count!=n+1 or mx>1.7: raise ArithmeticError((l,k,n,count,mx))
                out.writerow([l,k,n,W[n].real,W[n].imag,lo,hi,lower,.035,depth,steps,count,mx])
