"""An actual order-ab monopole coordinate change and its effect on the frozen scan.

The vector is xi^t = Y00 T(sigma) exp[-i nu(t-h)] with T=256 sigma^4(1-sigma)^4.
It fixes the radiation frame at both ends and peaks at T(1/2)=1.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import numpy as np
from numpy.polynomial import Polynomial as Poly
from numpy.polynomial import polynomial as pp
from numpy.polynomial import chebyshev as ch
import sys
from coupled_metric import HERE, DATA, DRIVE, NU, OMEGA, write_table
from curvature import ZERO, ORDERS, einstein
from phase_source import interval, first_metric, fourier_mode, background, quadrature, projections
from projections import master_source
from radial_fields import channel
from frozen_source import apply_pencil
sys.path.insert(0,str(HERE/"resolvent"))
from zerilli import Resolvent, nodal_to_cheb

X=Poly([0,1])
T=256*X**4*(1-X)**4
SHAPES={"symmetric":T, "antisymmetric":T*(2*X-1)}


def delta_master(sig,shape=T):
    f=1-sig
    b=1-2*sig**2
    cap=4+3*sig
    parent=channel(4,4)["parent"][:1200]/np.sqrt(6)
    u=pp.polyval(f,parent)
    uy=pp.polyval(f,pp.polyder(parent))
    K=(sig*(6+3*sig+1.5*sig**2)/cap+1j*OMEGA*b)*u+f*sig**2/2*uy
    dt=-f*shape.deriv()(sig)/2+1j*NU*b*Poly(shape.coef[2:])(sig)
    return -1j*OMEGA/np.sqrt(4*np.pi)*(shape(sig)*u+4*(2*K-cap*sig*u)*dt/(3*cap))


def tensor_crosscheck(shape):
    g=interval(.33,.65,26)
    u,wt=quadrature(12)
    r=g.r; f=g.y; sig=1-f
    base={ZERO:background(np.repeat(r,len(u)),np.tile(u,len(r))),
          (1,0):first_metric(g,u,1),(0,1):first_metric(g,u,-1)}
    pure=einstein(base,ORDERS)[2,1]
    vals=[2j*NU*f*shape(sig),-f*g.dr(NU,shape(sig)),0*sig,0*sig]
    rad=[]
    for v in vals:
        dv=g.dr(NU,v)
        rad.append([v,dv,g.dr(NU,dv)])
    base[1,1]=fourier_mode(0,0,NU,np.asarray(rad),u)
    diff=einstein(base,ORDERS)[2,1]-pure
    q=projections(r,u,wt,-diff,2,2)
    dq={k:g.dr(DRIVE,v) for k,v in q.items()}
    L=r*r*master_source(r,2,DRIVE,q,dq)[0]
    F=delta_master(sig,shape)
    ref=apply_pencil(sig,F,-g.dy(F),g.dy(g.dy(F)))
    select=np.arange(5,len(r)-5)
    return float(np.max(abs(L[select]-ref[select]))),float(np.max(abs(ref[select])))


def main():
    rows=[]
    for label,shape in SHAPES.items():
        error,scale=tensor_crosscheck(shape)
        for n,deg in [(48,26),(64,34),(88,42),(112,50)]:
            g=Resolvent(2,"even",n)
            sig=(1-np.cos(np.pi*np.arange(181)/180))/2
            c=nodal_to_cheb(delta_master(sig,shape))[:deg+1]
            c=np.pad(c,(0,n+1-len(c)))
            rhs=g.operator(DRIVE)@c
            drive=np.sqrt(6)*g.outgoing(DRIVE,rhs)
            pole=g.spectral_pole(.34671-.273915j)
            res=np.sqrt(6)*g.algebraic_residue(pole,rhs)
            rows.append(dict(shape=label,N=n,degree_F=deg,F_at_scri_abs=abs(delta_master(0.,shape)),
                             drive_change_re=drive.real,drive_change_im=drive.imag,
                             R1_change_re=res.real,R1_change_im=res.imag,
                             source_identity_error=error,source_identity_scale=scale))
        print(label,rows[-1])
    write_table("gauge_variation.csv",rows)


if __name__=="__main__":
    main()
