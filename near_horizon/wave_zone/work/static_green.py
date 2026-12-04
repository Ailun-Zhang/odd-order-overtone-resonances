"""Independent order-of-limits check. At extremality and synchrony use the
outgoing Tricomi solution, exact Euler Green function, and real quadrature.
At zero neutral frequency no contour continuation or spliced parent is used.
The Kerr stress/reconstruction and its angular projection are shared with the
finite-epsilon runs. Boundary truncations are varied."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from functools import lru_cache
from math import factorial
import csv
from parent import Parent,np,HERE,Jet,constants
from neutral import mesh,basis,source_panel
from tensor_source import stress
import mpmath as mp

class Synchronous(Parent):
    def __init__(self):
        A,_,delta,_,coeff=constants(24)
        self.e,self.a,self.w=0.,1.,1.+0j
        self.h=0j
        self.ang=coeff/np.sqrt(2*np.pi)
        self.lam=A-4+1-4
        self.rm=1.
        self.p=mp.mpc(-2.5,-2+delta)
        self.b=2*self.p+6+4j
        self.kA=self.p+5
        self.norm=mp.power(-2j,self.kA)

    def outer(self,r):
        z=mp.mpf(r)-1; p=self.p; t=-2j*z
        if z>70:
            # U(a,b,t) ~ t^-a sum (a)_k(1+a-b)_k/(-t)^k k!
            term=mp.mpc(1); total=term; deriv=mp.mpc(0)
            for j in range(1,20):
                term*=-(self.kA+j-1)*(self.kA-self.b+j)/(j*t)
                total+=term; deriv-=j*term/z
            P=z**-5*total
            dp=z**-5*(deriv-5*total/z)
        else:
            U=mp.hyperu(self.kA,self.b,t)
            dU=2j*self.kA*mp.hyperu(self.kA+1,self.b+1,t)
            P=self.norm*z**p*U
            dp=self.norm*z**p*(p*U/z+dU)
        fac=z**4*mp.exp(4j*mp.log(z/(1+z)))
        return complex(fac*P),complex(fac*(dp+(4/z+2j*(1+2/z))*P))


def integrate(n,na,zmin,zmax):
    md=Synchronous()
    t,d=mesh(n)
    th=(np.arange(na)+.5)*np.pi/na; m=np.cos(th)
    ab=basis(0.,1.,th)
    sample=lru_cache(None)(lambda r:stress(md,r,m))
    grid={zmin,zmax,.6,1.,2.}
    z=zmin
    while 2*z<zmax:
        z*=2; grid.add(z)
    grid=sorted(grid)
    total={q:np.zeros(2,complex) for q in (.6,1.,2.)}
    densities=[]
    for z1,z2 in zip(grid,grid[1:]):
        if z2/z1-1<1.e-8: continue
        z=z1+(1+t)*(z2-z1)/2; r=z+1
        D=2*d/(z2-z1)
        src=source_panel(md,r,D,th,sample,ab)*((r**2*z)[:,None])
        densities.append((z[n//2],*abs(src[n//2])))
        for query,answer in total.items():
            for k,L in enumerate((2,4)):
                kernel=(query**(1-L)*z**(L-2) if z2<=query+1.e-14
                        else query**(L+2)*z**(-L-3))
                cf=np.polynomial.chebyshev.chebfit(t,src[:,k]*kernel,n-1)
                deg=np.arange(0,n,2)
                answer[k]-=(z2-z1)*np.sum(cf[deg]/(1-deg**2))/(2*L+1)
    return total,np.array(densities)

if __name__=="__main__":
    mp.mp.dps=32
    with (HERE/"static_green.csv").open("w",newline="") as f:
        out=csv.writer(f); out.writerow("n na zmin zmax r L re im".split())
        for n,na,z0,z1 in ((14,28,2.**-12,128.),(18,36,2.**-15,512.)):
            vals,ds=integrate(n,na,z0,z1)
            for q,ans in vals.items():
                for k,L in enumerate((2,4)):
                    v=ans[k]; out.writerow((n,na,z0,z1,1+q,L,v.real,v.imag))
            np.savetxt(HERE/("static_source_%d.csv"%n),ds,delimiter=",",header="z,absS2,absS4",comments="")
            print(n,z0,z1,vals,flush=True)
