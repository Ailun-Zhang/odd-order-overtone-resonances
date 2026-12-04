'Split the radial compact source and the Bondi map by their raw inputs.\nThe affine part independent of h2 contains the first-order-only gauge products.\nLaurent transforms use x=1/r internally. Radial output uses sigma=2/r.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
WORK=Path(__file__).resolve().parents[1]
DATA=WORK.parent/"data"
sys.path[:0]=[str(WORK/"einstein"),str(WORK)]
import numpy as np
from bondi import (LaurentSphere,KC,K1,K2,rate,emm,first,second_fields,
                   key_lies,tensor_sources,covariant_source,sphere)
from curvature import ORDERS
from frozen_source import apply_pencil

COMPONENTS=("direct","44","00","10","20","30","40")
DRIVE=1j*rate(KC)


def write_rows(name,rows):
    with (DATA/name).open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def project_second(space,h2):
    """Project the RW input metric onto orthogonal scalar and axial harmonics."""
    out={"44":{(2,0):h2[2,0]}}
    mixed=h2[1,1]
    w=2*np.pi*space.w
    trace=np.einsum("vab,nvab->nv",space.inv_omega,mixed[:,:,2:,2:])/2
    for ell in range(5):
        y,_,_,xu,xp,*_=sphere(ell,0)(space.u)
        h=np.zeros_like(mixed)
        if ell%2==0:
            y=np.broadcast_to(y,space.u.shape)
            weight=w*y.conj()
            hab=np.einsum("v,nvab->nab",weight,mixed[:,:,:2,:2])
            angular_trace=trace@weight
            h[:,:,:2,:2]=hab[:,None]*y[None,:,None,None]
            h[:,:,2:,2:]=angular_trace[:,None,None,None]*y[None,:,None,None]*space.omega
        else:
            X=np.stack(np.broadcast_arrays(xu,xp),axis=-1)
            raised=np.einsum("vij,vj->vi",space.inv_omega,X)
            coeff=np.einsum("v,vi,nvai->na",w,raised.conj(),mixed[:,:,:2,2:])/(ell*(ell+1))
            h[:,:,:2,2:]=coeff[:,None,:,None]*X[None,:,None,:]
            h[:,:,2:,:2]=h[:,:,:2,2:].swapaxes(-2,-1)
        out[str(ell)+"0"]={(1,1):h}
    return out


def strain_contact(space,b1,b2):
    total=0j
    w=rate(KC)
    for k in b2:
        j=(KC[0]-k[0],KC[1]-k[1])
        c2=space.coeff(b2[k][:,:,2:,2:],-1)
        c1=space.coeff(b1[j][:,:,2:,2:],-1)
        prod=2*space.projected_tensor_product(c1[None],c2[None],2,2)[0]
        total+=(rate(k)*rate(j)/w-w)*prod/24
    return total


def scri_source(space,metric):
    q=tensor_sources(space,metric,ORDERS,[(KC,2,2)])[2,2]
    return space.f**(-4*rate(KC))*covariant_source(space,2,KC,q)[0]/space.x**2


def compute_space(space):
    parents={k:first(space,mirror=k==(0,1)) for k in K1}
    h1={k:v[1] for k,v in parents.items()}
    xi1={k:v[2] for k,v in parents.items()}
    b1={k:v[3] for k,v in parents.items()}
    h2=second_fields(space,parents)
    modes=project_second(space,h2)
    mixed_sum=sum(h[1,1] for h in modes.values() if (1,1) in h)
    relative_split=np.max(np.abs(mixed_sum-h2[1,1]))/np.max(np.abs(h2[1,1]))
    base={(0,0):space.g0(),**h1}
    direct_raw=scri_source(space,base)
    direct2=key_lies(space,xi1,{k:-(h1[k]+b1[k])/2 for k in K1})
    direct_tr={}
    for k in K2:
        tr=0
        for j in K1:
            other=(k[0]-j[0],k[1]-j[1])
            if other in b1:
                a=b1[j][:,:,2:,2:]
                b=b1[other][:,:,2:,2:]
                tr+=np.einsum("vab,nvbc,vcd,nvda->nv",space.inv_omega,a,space.inv_omega,b)
        direct_tr[k]=tr/(2*space.r[:,None]**2)
    ll=key_lies(space,xi1,{k:(2*h1[k]+b1[k])/6 for k in K1})
    triple_lie=key_lies(space,xi1,ll)[KC]
    results={}
    for part in (*COMPONENTS,"full"):
        if part=="direct":
            inp=direct2
            raw=direct_raw
            j=triple_lie.copy()
        elif part=="full":
            inp={k:h2[k]+direct2[k] for k in K2}
            raw=scri_source(space,{**base,**h2})
            j=triple_lie-key_lies(space,xi1,h2)[KC]
        else:
            inp=modes[part]
            raw=scri_source(space,{**base,**inp})-direct_raw
            j=-key_lies(space,xi1,inp)[KC]
        xi,b={},{}
        for k,metric in inp.items():
            tr=direct_tr[k] if part in ("full","direct") else 0
            xi[k],b[k]=space.to_bondi(metric,rate(k),emm(k),tr)
        j-=key_lies(space,xi,b1)[KC]
        shift=space.master(j,rate(KC),2,2)*space.f**(-4*rate(KC))
        results[part]=(raw,shift,strain_contact(space,b1,b))
    return results,relative_split


def field_columns(value):
    return dict(re=float(value.real),im=float(value.imag))


def power_counter(sigma,j,c):
    """c is the coefficient of r**j in the regularizing master."""
    val=c*(2/sigma)**j
    return apply_pencil(sigma,val,-j*val/sigma,j*(j+1)*val/sigma**2)


def first_pass(spec,tag):
    space=LaurentSphere(*spec)
    vals,split=compute_space(space)
    sigma=2*space.x
    ctr,endpoint,check=[],[],[]
    for part,(raw,shift,d) in vals.items():
        reg=raw.copy()
        lie={j:space.coeff(shift,-j) for j in range(4)}
        co={}
        for j in (3,2,1):
            basis=power_counter(sigma,j,1)
            co[j]=-space.coeff(reg,-j-1)/space.coeff(basis,-j-1)
            reg+=co[j]*basis
        remaining=space.coeff(reg,-1)*2
        log_co=remaining/(4j*DRIVE)
        co[0]=lie[0]
        reg+=power_counter(sigma,0,co[0])
        for j in range(4):
            ctr.append(dict(component=part,term=f"c{j}",**field_columns(co[j])))
            ctr.append(dict(component=part,term=f"lie_c{j}",**field_columns(lie[j])))
        ctr.append(dict(component=part,term="D",**field_columns(d)))
        ctr.append(dict(component=part,term="log_sigma",**field_columns(log_co)))
        for j in range(-5,13):
            endpoint.append(dict(component=part,power=j,**field_columns(space.coeff(reg,j)/2**j)))
        check.append(dict(component=part,metric_split_relerr=split,
            raw_sum_relerr=np.max(abs(sum(v[0] for k,v in vals.items() if k!="full")-vals["full"][0]))/np.max(abs(vals["full"][0])),
            max_pole_after_power=max(abs(space.coeff(reg,i)/2**i) for i in (-5,-4,-3,-2)),
            lie_minus_required_max=max(abs(lie[j]-co[j]) for j in (1,2,3)),
            remaining_sigma_m1=abs(remaining),
            shift_sum_relerr=np.max(abs(sum(v[1] for k,v in vals.items() if k!="full")-vals["full"][1]))/np.max(abs(vals["full"][1]))))
        print(part,"remaining -1",remaining,"log",log_co,"c0",co[0],"D",d,flush=True)
    write_rows("bondi_parts_counterterms"+tag+".csv",ctr)
    write_rows("bondi_parts_scri"+tag+".csv",endpoint)
    write_rows("bondi_parts_checks"+tag+".csv",check)
    return ctr,endpoint,check


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rho",type=float,default=.025)
    parser.add_argument("--n",type=int,default=64)
    parser.add_argument("--nu",type=int,default=14)
    parser.add_argument("--parent",type=int,default=20)
    parser.add_argument("--second",type=int,default=15)
    parser.add_argument("--tag",default="")
    a=parser.parse_args()
    first_pass((a.rho,a.n,a.nu,a.parent,a.second),a.tag)
