"""Physical-drive full Einstein-source and Bondi-strain solve for one parent tuple."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
import os
import time
for variable in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[variable]="1"

import mixed_inputs
from mixed_inputs import (Channel, DATA, FREQ, binary, binary_field, parent, series_eval,
                          weight)
import numpy as np
from numpy.polynomial import polynomial as P
from coupled_metric import metric_fields
from curvature import einstein
from projections import background, master_source, quadrature
from phase_source import fourier_mode, projections, ring
from radial import reconstruction
from multidomain import MultiDomain
from split_source import circle_values
from sample import BOUNDS
from frozen_source import apply_pencil
import bondi
from verify_bondi import endpoint


def raw_source(mode,grid,angular,check=None):
    """One coefficient of G after inserting every pair metric at its own frequency."""
    u,weights=quadrature(angular)
    r=grid.r
    g={mode.zero:background(np.repeat(r,len(u)),np.tile(u,len(r)))}
    for key,label in zip(mode.K1,mode.labels):
        w=FREQ[label]
        coeff=parent(label)
        v=series_eval(coeff,grid.y)/np.sqrt(6)
        vr=grid.yp*series_eval(coeff,grid.y,1)/np.sqrt(6)+1j*w*grid.hp*v
        jets=np.asarray(reconstruction()(r,w,v,vr)).reshape(4,3,len(r))
        g[key]=fourier_mode(2,mode.m(key),w,jets,u)
    pure=einstein(g,mode.orders[:-1])
    for key,ell,m in mode.sectors():
        tag=mode.pairs[key][2]
        scale=weight(tag,ell)
        if scale==0:
            continue
        w=mode.freq(key)
        q=projections(r,u,weights,-pure[key],ell,m)
        z,dz=binary_field(tag,ell,grid) if ell>=2 else (None,None)
        fields=metric_fields(grid,(ell,m),q,z,dz,w)
        jets=[]
        for val in fields:
            val=scale*val
            dv=grid.dr(w,val)
            jets.append([val,dv,grid.dr(w,dv)])
        h=fourier_mode(ell,m,w,np.asarray(jets),u)
        g[key]=tuple(a+b for a,b in zip(g[key],h)) if key in g else h
    w=mode.freq(mode.KC)
    full=einstein(g,mode.orders)
    q=projections(r,u,weights,-full[mode.KC],2,2)
    dq={name:grid.dr(w,z) for name,z in q.items()}
    if check is not None:
        check(r,u,weights,pure,full,q,dq)
    return r*r*master_source(r,2,w,q,dq)[0]


def scri_data(mode,rho,angular):
    bondi.configure(mode)
    s=bondi.LaurentSphere(rho,56,angular,20,14)
    v=bondi.cubic_asymptotics(s,True)
    rate=-1j*mode.freq(mode.KC)
    shift=v["shift"]*s.f**(-4*rate)
    coeff={j:s.coeff(shift,j) for j in range(-3,1)}
    regular=endpoint(s,v,coeff,rate)
    source=np.array([s.coeff(regular,j)/2**j for j in range(11)])
    poles=np.array([s.coeff(regular,-j)*2**j for j in range(1,6)])
    shear_error=max([abs(measured-binary(mode.pairs[key][2],ell)[3])
                     for (key,ell),measured in v["quadratic_shears"].items()
                     if weight(mode.pairs[key][2],ell)==1]+[0.])
    checks={"shear_error":shear_error,
            "scri_pole":max(abs(s.coeff(regular,j)) for j in range(-5,0)),
            "lie_residual":max(abs(s.coeff(v["difference"],j)) for j in range(-4,3))}
    return np.array([coeff[-j] for j in range(4)]),v["contact"],source,checks,poles


def horizon_term(s,k,w):
    y=1-s
    return apply_pencil(s,-k*s/y,-k/y**2,-2*k/y**3,w)


def scri_term(s,coeff,w):
    return sum(apply_pencil(s,b*(2/s)**j,-j*b*(2/s)**j/s,
                            j*(j+1)*b*(2/s)**j/s**2,w) for j,b in enumerate(coeff))


def endpoints(name,mode,tag,rho,h_radius,angular):
    w=mode.freq(mode.KC)
    coeff,contact,left,checks,poles=scri_data(mode,rho,max(14,angular+4))
    g=ring(0.,h_radius,72)
    raw=raw_source(mode,g,angular)
    powers=np.fft.fft(raw)/len(raw)
    k=powers[-2]*h_radius**2/(1+4j*w)
    hs=raw+horizon_term(1-g.y,k,w)
    hco=np.fft.fft(hs)/len(hs)
    right=hco[:22]/h_radius**np.arange(22)
    checks["horizon_pole"]=abs(hco[-1]*h_radius)
    print("endpoint",name,checks,"D",contact,"k",k,flush=True)
    np.savez(DATA/f"end_{name}_{tag}.npz",coeff=coeff,D=contact,left=left,right=right,k=k,
             poles=poles,**checks)
    return coeff,contact,left,right,k


def solve(name,angle,degree,angular,points,tag,rho,h_radius,primary_only=False,logfix=False):
    started=time.monotonic()
    mode=Channel(name)
    w=mode.freq(mode.KC)
    ep_file=DATA/f"end_{name}_{tag}.npz"
    if not ep_file.exists():
        endpoints(name,mode,tag,rho,h_radius,angular)
    with np.load(ep_file) as d:
        coeff,D,left,right,k=[d[key] for key in ("coeff","D","left","right","k")]
        poles=d["poles"] if "poles" in d else None
    comp=None
    if logfix:
        from logfix import Completion
        comp=Completion({j:poles[j-1] for j in range(1,6)},w)
        print("completion d",comp.d,"b",comp.b,"leftover",comp.leftover,flush=True)
    grid=MultiDomain(angle=angle,degree=degree,boundaries=BOUNDS)
    ratios=[]
    # Store the raw force independently of the endpoint splice for comparison.
    mask=(abs(grid.sigma)>=.016)&(abs(1-grid.sigma)>=.11)
    raw={}
    source_path=DATA/f"nodes_{name}_{tag}.csv"
    if source_path.exists():
        with source_path.open() as f:
            raw={float(row["t"]):complex(float(row["re"]),float(row["im"])) for row in csv.DictReader(f)}
    with source_path.open("a",newline="") as f:
        writer=csv.writer(f)
        if not raw:
            writer.writerow(["t","sigma_re","sigma_im","re","im"])
        for t in np.unique(grid.t[mask]):
            if t in raw:
                continue
            s=t/(grid.a+(1-grid.a)*t)
            val=circle_values([1-s],n=points,step=.27,angular=angular,
                              source_fn=lambda g,na:raw_source(mode,g,na))[0,0]
            raw[t]=val
            writer.writerow([t,s.real,s.imag,val.real,val.imag])
            f.flush()
    with (DATA/"ky_fig3_z22.csv").open() as f:
        figure=next(r for r in csv.reader(f) if r[0]==name and r[1]=="0.00")
    ref=complex(float(figure[2]),float(figure[3]))
    with (DATA/f"result_{name}_{tag}.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow(["channel","angle","degree","angular","ring_points","scri_cut","horizon_cut",
                      "z_re","z_im","fig_re","fig_im","ratio_re","ratio_im","abs_ratio","arg_ratio",
                      "log_b_re","log_b_im"])
        joins=((.021,.13,11),) if primary_only else ((.021,.13,11),(.017,.115,10),(.025,.15,9))
        for cut,hcut,nterms in joins:
            s=grid.sigma;y=1-s
            near=abs(s)<cut
            hor=abs(y)<hcut
            bulk=~(near|hor)
            force=np.empty_like(s)
            force[near]=P.polyval(s[near],left[:nterms])+horizon_term(s[near],k,w)
            force[hor]=P.polyval(y[hor],right)+scri_term(s[hor],coeff,w)
            force[bulk]=([raw[t] for t in grid.t[bulk]]+scri_term(s[bulk],coeff,w)
                         +horizon_term(s[bulk],k,w))
            if comp is not None:
                force[bulk]+=comp.source(s[bulk])
                force[hor]+=comp.source(s[hor])
                force[near]+=comp.near(s[near])
            z=np.sqrt(6)*(grid.outgoing(w,grid.source_rhs(force))+D)
            ratio=z/ref
            b=comp.b if comp is not None else 0j
            out.writerow([name,angle,degree,angular,points,cut,hcut,z.real,z.imag,ref.real,ref.imag,
                          ratio.real,ratio.imag,abs(ratio),np.angle(ratio),b.real,b.imag])
            ratios.append(z)
    print(name,tag,"z",ratios[0],"ratio",ratios[0]/ref,"splice spread",
          max(abs(z-ratios[0]) for z in ratios),"seconds",time.monotonic()-started,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("channel",choices=["00c0","01c0","00c1","11c0","01c1","11c1"])
    p.add_argument("--tag",required=True)
    p.add_argument("--angle",type=float,default=64.)
    p.add_argument("--degree",type=int,default=12)
    p.add_argument("--angular",type=int,default=9)
    p.add_argument("--points",type=int,default=20)
    p.add_argument("--rho",type=float,default=.023)
    p.add_argument("--h-radius",type=float,default=.21)
    p.add_argument("--primary-only",action="store_true")
    p.add_argument("--only",default="",
                   help="comma list of pair[:ell] sectors kept with weight 1; 'none' keeps none")
    p.add_argument("--scale",default="",
                   help="comma list pair[:ell]=complex multipliers applied after --only")
    p.add_argument("--lip",default="",help="comma list pair=plus|minus for on-axis pairs")
    p.add_argument("--logfix",action="store_true",
                   help="complete residual scri poles and logarithm of a partial source (s0=1)")
    a=p.parse_args()

    def sector(item):
        tag,_,ell=item.partition(":")
        return (tag,int(ell) if ell else None)

    if a.only:
        mixed_inputs.WEIGHTS[None,None]=0.
        if a.only!="none":
            for item in a.only.split(","):
                mixed_inputs.WEIGHTS[sector(item)]=1.
    for item in filter(None,a.scale.split(",")):
        key,_,val=item.partition("=")
        mixed_inputs.WEIGHTS[sector(key)]=complex(val.replace("i","j"))
    for item in filter(None,a.lip.split(",")):
        key,_,val=item.partition("=")
        assert val in ("plus","minus")
        tag,_,ell=key.partition(":")
        mixed_inputs.LIPS[(tag,int(ell)) if ell else tag]=val
    print("weights",mixed_inputs.WEIGHTS,"lips",mixed_inputs.LIPS,flush=True)
    solve(a.channel,a.angle,a.degree,a.angular,a.points,a.tag,a.rho,a.h_radius,a.primary_only,
          a.logfix)
