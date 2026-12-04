"""Daughter overlap of the part carrying the measured axial charge, 1.2<=r<=2.

The section H_J=(J_lin/chi) exp(-q tau) g is defined only on this slab.
The remaining neutral metric has zero linear axial charge there. H_J is not
a binary solution by itself. Independent calculation uses the conformal
Einstein transformation and the EH current of (J_lin/chi) exp(-q tau) h.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
from functools import lru_cache

import numpy as np
from scipy import special
from numpy.polynomial import Chebyshev

from axial_constraint import HERE,PROJECTION_DIR,ETA,P,hertz,radial,smooth,fields,data,kerr,einstein
from gauge_interface import Shell,surface_current
from gravity_controls import calibrate,K2
from fields import matrix


class ChargeSlab:
    def __init__(self,e,deg,cal):
        self.e=e
        a,kap=np.sqrt(1-e*e),e/(2*(1+e))
        hs=[smooth(e,n,22,12,-P.imag,ETA)[0] for n in (0,1)]
        ws=[a/(1+e)-1j*kap*s for s in hs]
        self.shell=Shell(e,ws,42)
        self.shell.dual_mix=cal
        self.q=2*self.shell.primed[0].real
        self.be=e*self.shell.d
        def actual(logz):
            x=np.exp(logz)/self.be
            return fields(e,x,hs[0],ws[0],42,.045)
        logs = np.polynomial.chebyshev.chebpts2(deg+1)
        xmin,xmax=np.log(.2),0.
        grid=(xmin+xmax)/2+logs*(xmax-xmin)/2
        vals=np.array([actual(z)[0]/a for z in grid])
        self.func=Chebyshev.fit(grid,vals,deg,domain=[xmin,xmax])
        self.der=self.func.deriv()
        self.dd=self.der.deriv()
        self.interp_error=0.
        self.deriv_error=0.
        for z in (.227,.305,.57,.814):
            l=np.log(z)
            j,dj=actual(l)[:2]
            self.interp_error=max(self.interp_error,abs(j/a-self.func(l)))
            self.deriv_error=max(self.deriv_error,abs(dj*z/(self.be*a)-self.der(l)))

    @lru_cache(None)
    def sample(self,l):
        x=np.exp(l)/self.be
        z,gb,bg,h,left,wt=self.shell.modes(x)
        val,dx,ddx=self.func(l),self.der(l)/x,(self.dd(l)-self.der(l))/x**2
        q=self.q
        alpha=val+(z-x)*dx+(z-x)**2*(ddx/2)
        H=data(matrix(lambda i,j:alpha*gb[i][j]),-q,0,len(wt))
        direct=-einstein(bg,h,H)[3]
        gi=np.linalg.inv(bg[0])
        bup=gi@left[0]@gi
        def project(t):
            return wt@np.einsum("nij,nij->n",bup,t)
        # D_g E_g[alpha g], differentiating -nabla nabla alpha + g Box alpha.
        grad=np.array([-q*val,dx,0,0])
        dd=np.zeros((4,4))
        dd[0,:]=dd[:,0]=-q*grad
        dd[1,1]=ddx
        def lower(d):
            return (d.swapaxes(1,2)+d.transpose(0,2,3,1)-d)/2
        conn=np.einsum("nrm,nmij->nrij",gi,lower(bg[1]))
        dc=np.einsum("nrm,nmij->nrij",gi,lower(h[1])-np.einsum("nab,nbij->naij",h[0],conn))
        cov=dd-np.einsum("nkij,k->nij",conn,grad)
        dconn=np.einsum("nkij,k->nij",dc,grad)
        trace=lambda u,v:np.einsum("nij,nij->n",u,v)
        box=trace(gi,cov)
        dbox=-trace(gi@h[0]@gi,cov)-trace(gi,dconn)
        remainder=-(dconn+h[0]*box[:,None,None]+bg[0]*dbox[:,None,None])
        part=(val*h[0],val*h[1]+grad[None,:,None,None]*h[0][:,None])
        dt=self.shell.primed[1]-self.shell.primed[0]-q
        flux=surface_current(bg,part,left,wt,1)
        time=dt*surface_current(bg,part,left,wt,0)
        fac=P/K2
        return fac*np.array([x*project(direct),x*(project(remainder)+time),flux])


def main():
    with np.load(PROJECTION_DIR/"gravity_primary_metrics.npz") as f:
        cal,_,_=calibrate(dict(f),17,44,6)
    original=hertz.radial
    hertz.radial=radial
    try:
        with (HERE/"charge_projection.csv").open("w",newline="") as f:
            out=csv.writer(f)
            out.writerow(("eps charge_degree rlow rhigh gauss projected_bulk conformal_remainder_plus_time "
                          "range_flux_difference abs_reconstruction_error abs_charge_interp_error abs_log_deriv_error").split())
            for e in (.01,.0025,.000625,.00015625):
                for degree in (12,18):
                    slab=ChargeSlab(e,degree,cal)
                    for zl,zh in ((.2,.4),(.4,.65),(.65,1.)):
                        ll,lh=np.log(zl),np.log(zh)
                        flux=slab.sample(lh)[2]-slab.sample(ll)[2]
                        for order in (8,14):
                            u,wt=special.roots_legendre(order)
                            vals=np.array([slab.sample(ll+(1+y)*(lh-ll)/2) for y in u])
                            vol,rem,_=(lh-ll)/2*(wt@vals)
                            err=abs(vol-rem-flux)
                            out.writerow((e,degree,1+zl,1+zh,order,vol,rem,flux,err,
                                          slab.interp_error,slab.deriv_error))
                            if order==14 and degree==18:
                                print("slab",e,1+zl,1+zh,vol,"error",err,"fit",slab.interp_error,flush=True)
                    slab.sample.cache_clear()
                    slab.shell.modes.cache_clear()
                    f.flush()
    finally:
        hertz.radial=original


if __name__=="__main__":
    main()
