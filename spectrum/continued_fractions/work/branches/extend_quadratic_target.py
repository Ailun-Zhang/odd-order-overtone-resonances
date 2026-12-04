"""Verify the (6,2,k=3) near-horizon target all the way to Schwarzschild."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv, math, sys
import numpy as np
import mpmath as mp
from near_radial import solve_x
from angular_check import ROOT
sys.path.insert(0,str(ROOT/'work/solver'))
from leaver import solve

L,M,K=6,2,3


def backward(a,w,dep=1200,inv=12):
    ep=math.sqrt((1-a)*(1+a))
    x,A,err=solve_x(L,M,K,a,ep,(w-a*M/2)/ep,dep,inversion=inv)
    if err>1e-8: raise ArithmeticError((a,w,err))
    return a*M/2+ep*x,A


def schwarz_mp(w,depth):
    mp.mp.dps=48
    def cf(z):
        z=mp.mpc(z)
        c0=3-4j*z; c1=-4+16j*z; c2=1-8j*z
        c3=32*z*z+8j*z-39
        c4=-1-16*z*z
        # c4 also has imaginary -2(2s+3) i w -2 i x = 0 at s=-2,x=w.
        u=-mp.sqrt(-4j*z)
        ratio=1+u/mp.sqrt(depth)+(-mp.mpf('2.75')-4j*z)/depth
        j0=12
        for j in range(depth,j0,-1):
            ratio=-(j*(j+c2-3)+c4-c2+2)/(j*(-2*j+c1+2)+c3+(j+1)*(j+c0)*ratio)
        left=0
        for j in range(j0):
            left=-(j+1)*(j+c0)/(j*(-2*j+c1+2)+c3+(j*(j+c2-3)+c4-c2+2)*left)
        j=j0
        return (j+1)*(j+c0)*ratio+j*(-2*j+c1+2)+c3+(j*(j+c2-3)+c4-c2+2)*left
    return mp.findroot(cf,(mp.mpc(w),mp.mpc(w)+mp.mpc('0.000001','0.000001')),tol=mp.mpf('1e-40'))


def main():
    t=np.genfromtxt(ROOT/'data/branch_tracks.csv',names=True,delimiter=',')
    anchor=t[(t['l']==L)&(t['m']==M)&(t['k']==K)&(t['chi']==.5)][0]
    w=anchor['Re']+1j*anchor['Im']
    last=None
    back={}
    for i in range(100,-1,-1):
        a=i/200
        pred=w if last is None else 2*w-last
        w0,A=backward(a,pred)
        if abs(w0-pred)>.015: raise ArithmeticError(('step',i,w0,pred))
        last,w=w,w0
        if i%10==0:
            wd,Ad=backward(a,w,dep=3000,inv=14)
            back[i]=(wd,Ad,abs(wd-w))
    z0=schwarz_mp(back[0][0],800)
    z1=schwarz_mp(complex(z0),1400)
    if abs(complex(z1)-back[0][0])>2e-10: raise ArithmeticError(('endpoint',z1,back[0]))
    print('Schwarzschild (800,1400)',mp.nstr(z0,36),mp.nstr(z1,36),'shift',mp.nstr(abs(z0-z1),4))
    # Independent radial coefficients, angular CF and C elimination, run
    # in the opposite direction with twice the step density.
    fwd={}
    w=complex(z1)
    last=None
    A=40+0j
    for i in range(201):
        a=i/400
        pred=w if last is None else 2*w-last
        wc,A=solve(L,M,K,a,pred,A_guess=A,N=1600,rinv=11)
        if abs(wc-pred)>.01: raise ArithmeticError(('forward',a,pred,wc))
        last,w=w,wc
        if i%20==0: fwd[i//2]=w
    with (ROOT/'data/quadratic_target_extension.csv').open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['chi','eps','Re','Im','A_re','A_im','abs_change_N1200_to_3000',
                      'abs_reverse_forward_difference','Re_schwarzschild_mp48','Im_schwarzschild_mp48'])
        for i in sorted(back):
            a=i/200; w,A,shift=back[i]
            assert abs(w-fwd[i])<3e-10,(i,w,fwd[i])
            out.writerow([a,math.sqrt((1-a)*(1+a)),w.real,w.imag,A.real,A.imag,shift,abs(w-fwd[i]),
                          mp.nstr(z1.real,32) if not i else '',mp.nstr(z1.imag,32) if not i else ''])
    print('max forward-back separation:', max(abs(pair[0]-fwd[i]) for i,pair in back.items()))


if __name__=='__main__':
    main()
