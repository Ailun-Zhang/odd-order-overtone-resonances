"""Verify the mixed Taylor coefficient by two Cauchy integrals of the unexpanded Einstein tensor."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import numpy as np
from coupled_metric import Coupled, OMEGA, write_table
from projections import background, quadrature, even_metric, project
from radial import rw_radial


def ordinary_curvature(metric):
    """Explicit-index Christoffels and their derivatives, independent of the bivariate recurrence."""
    g,d,dd=metric
    inv=np.linalg.inv(g)
    di=-np.einsum("...ae,...xef,...fb->...xab",inv,d,inv,optimize=True)
    c1=np.empty(g.shape[:-2]+(4,4,4),complex)
    dc1=np.empty(g.shape[:-2]+(4,4,4,4),complex)
    for a,b,c in np.ndindex(4,4,4):
        c1[...,a,b,c]=(d[...,b,a,c]+d[...,c,a,b]-d[...,a,b,c])/2
        dc1[...,:,a,b,c]=(dd[...,:,b,a,c]+dd[...,:,c,a,b]-dd[...,:,a,b,c])/2
    gam=np.einsum("...ae,...ebc->...abc",inv,c1,optimize=True)
    dg=(np.einsum("...xae,...ebc->...xabc",di,c1,optimize=True)+
        np.einsum("...ae,...xebc->...xabc",inv,dc1,optimize=True))
    Ric=np.empty_like(g)
    for a,b in np.ndindex(4,4):
        Ric[...,a,b]=sum(dg[...,i,i,a,b]-dg[...,b,i,a,i] for i in range(4))
        for i,j in np.ndindex(4,4):
            Ric[...,a,b]+=gam[...,i,i,j]*gam[...,j,a,b]-gam[...,i,b,j]*gam[...,j,a,i]
    return Ric-g*np.einsum("...ab,...ab->...",inv,Ric)[...,None,None]/2


def cauchy_at(r,coupled,rad,order):
    u,weight=quadrature(coupled.angle_order)
    g0=background(r,u)
    h=even_metric(u,2,2,OMEGA,rw_radial(r,48))
    h2=coupled.second(r,u)
    a=rad*np.exp(2j*np.pi*np.arange(order)/order)
    coeff=np.zeros_like(g0[0])
    for b in a:
        bundle=[]
        for g,lin,sq,mix in zip(g0,h,h2[2,0],h2[1,1]):
            x=a.reshape((-1,)+(1,)*g.ndim)
            bundle.append(g[None]+x*lin+b*lin.conj()+x**2*sq+x*b*mix)
        cur=ordinary_curvature(bundle)
        coeff+=np.sum(cur/(a[:,None,None,None]**2*b),axis=0)/order**2
    z=project(r,u,weight,-coeff,2,2)
    target=coupled.residuals_and_cubic(r)[0]
    fields=("Qtt","Qtr","Qrr","Qt","Qr","Qb","Qsharp")
    absdiff=max(abs(z[k]-target[k]) for k in fields)
    return dict(r=r,amplitude_radius=rad,quadrature_order=order,abs_projected_difference=absdiff,
                relative_to_channel_max=absdiff/max(abs(target[k]) for k in fields))


if __name__=="__main__":
    g=Coupled(2.6,8.,26,12)
    rows=[cauchy_at(r,g,rad,12) for r in (3.15,4.,6.75) for rad in (.032,.051)]
    write_table("mixed_cubic_exact_tensor_check.csv",rows)
    print(rows)
