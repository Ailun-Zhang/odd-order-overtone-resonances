"""Bidirectional full-path continuation with independent ang/radial checks on the grid."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from concurrent.futures import ProcessPoolExecutor
import csv, math, sys
import numpy as np
from angular_check import ROOT
from near_radial import seed,solve_x
from label_quadratic_ancestors import schwarz_roots
from trace_zdms import GRID,MULTIPOLES,required_depth,OUTCOLS
sys.path.insert(0,str(ROOT/'work/solver'))
from leaver import solve

DATA=ROOT/'data'


def run(label):
    l,m,k=label
    y0=seed(l,m,k)
    grid_angles=np.arccos(GRID['chi'])
    def follow(reverse,start,Astart):
        js=list(range(len(GRID)))
        if reverse: js.reverse()
        w,A=start,Astart
        theta=grid_angles[js[0]]
        wpast=Apast=None
        past=theta
        out={}
        for j in js:
            stop=grid_angles[j]
            direction=1 if reverse else -1
            while (stop-theta)*direction>2e-14:
                # A denser grid through the branch interactions, together with a
                # logarithmically resolving step close to extremality.
                h=min(abs(stop-theta),(.0015 if reverse else .00095),
                      (.041 if reverse else .027)*theta)
                while True:
                    new=theta+direction*h
                    a=math.cos(new); ep=math.sin(new)
                    f=(new-theta)/(theta-past) if wpast is not None else 0
                    pred=w+(w-wpast)*f if wpast is not None else w
                    pa=A+(A-Apast)*f if Apast is not None else A
                    inv=max(k,int(round(-pred.imag/.23-.4)))+(0 if reverse else 1)
                    dep=max(460,int(10/ep))
                    try:
                        wc,Ac=solve(l,m,k,a,pred,pa,N=dep,rinv=inv,eps=ep)
                        err=abs(wc-pred)
                    except (ArithmeticError,ValueError):
                        err=np.inf
                    if err<min(.0025,.055*ep) and wc.real>0 and wc.imag<0: break
                    h*=.5
                    if h<2e-7: raise ArithmeticError((label,reverse,theta,err))
                past,theta,wpast,w,Apast,A=theta,new,w,wc,A,Ac
            a,ep=float(GRID[j]['chi']),float(GRID[j]['eps'])
            inv=max(k,int(round(-w.imag/.23-.4)))
            dep=max(1200,required_depth(ep,w))
            x=(w-a*m/2)/ep
            xx,AA,rr=solve_x(l,m,k,a,ep,x,dep,inversion=inv)
            xd,Ad,rd=solve_x(l,m,k,a,ep,xx,2*dep,inversion=inv+2)
            wd=a*m/2+ep*xd
            if rd>2e-7 or abs(wd-w)>2e-8:
                raise ArithmeticError(('polish',label,reverse,j,rd,abs(wd-w)))
            out[j]=(wd,Ad,rd,2*dep,ep*abs(xd-xx),abs(wd-w))
            w,A=wd,Ad
        return out
    a,ep=GRID[-1]
    x,A,e=solve_x(l,m,k,a,ep,y0,3600)
    back=follow(True,a*m/2+ep*x,A)
    roots=schwarz_roots(l,{2:6,3:10,4:14,5:13,6:16}[l])
    n=int(np.argmin(abs(roots-back[0][0])))
    if abs(roots[n]-back[0][0])>1e-8: raise ArithmeticError(('ancestry',label,back[0],n))
    forward=follow(False,roots[n],l*(l+1)-2)
    rows=[]
    for j in range(len(GRID)):
        w,A,e,N,sh,pred=back[j]; wf,Af,*_=forward[j]
        fd=abs(w-wf)
        if fd>2e-9 or abs(A-Af)>2e-7: raise ArithmeticError(('closure',label,j,w,wf,fd))
        rows.append((l,m,k,*GRID[j],w.real,w.imag,A.real,A.imag,e,N,sh,pred/GRID[j]['eps'],n,fd))
    return rows


def read_previous(path):
    old={}
    if path.exists():
        with path.open(newline='') as f:
            for r in csv.DictReader(f):
                label=tuple(int(r[c]) for c in ('l','m','k'))
                old[label,float(r['chi'])]=r
    return old


def main():
    old=read_previous(DATA/'branch_extended_tracks.csv')
    audit_path=DATA/'branch_continuation_audit.csv'
    historical=read_previous(audit_path)
    labels=[(l,m,k) for l,m in MULTIPOLES for k in range(4)]
    # Independent mode labels are parallel; each individual path is sequential.
    with ProcessPoolExecutor(max_workers=6) as pool:
        jobs={lab:pool.submit(run,lab) for lab in labels}
        audit=[]
        for lab in labels:
            rows=jobs[lab].result()
            counts=0
            for row in rows:
                r=old.get((lab,row[3]))
                prev_n=int(r['schwarzschild_n']) if r else ''
                diff=abs(complex(float(r['Re']),float(r['Im']))-complex(row[5],row[6])) if r else 0.
                # Retain the original failed comparison on a reproducibility
                # rerun if the newly computed audited pole agrees with it.
                first=historical.get((lab,row[3]))
                if first and first['previous_schwarzschild_n'] and abs(
                        complex(float(first['Re']),float(first['Im']))-complex(row[5],row[6]))<2e-9:
                    diff=float(first['previous_frequency_difference'])
                    prev_n=int(first['previous_schwarzschild_n'])
                counts+=diff>2e-8
                audit.append((*row,prev_n,diff))
            print(lab, 'Sch n',rows[0][-2], 'changed',counts,flush=True)
    with audit_path.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow([*OUTCOLS,'schwarzschild_n','forward_difference','previous_schwarzschild_n','previous_frequency_difference'])
        writer.writerows(audit)


if __name__=='__main__':
    main()
