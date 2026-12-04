'Decaying Bondi mass, axial angular momentum and linear momentum at the final rest cut.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
from radial import WORK,R46,angular,eig,Rung
import numpy as np
from scipy import linalg,special


def moment(c):
    _,mu,_ = angular(-2)
    v = eig(-2,c)[1]
    v /= np.linalg.norm(v)
    algebra = np.vdot(v,mu@v).real
    x,wt = special.roots_legendre(80)
    ell = np.arange(len(v))
    pol = (1+x)**2*sum(z*np.sqrt((2*k+5)/32)*special.eval_jacobi(k,0,4,x) for k,z in enumerate(v))
    density = wt*abs(pol)**2
    return algebra,abs(algebra-density@x),density.sum()


def charges(e,w):
    z,err,norm = moment(np.sqrt(1-e*e)*w)
    E = e*abs(w)**2/(32*np.pi*(-w.imag))
    J = e*2*w.real/(32*np.pi*(-w.imag))
    return np.array([E,J,E*z]),z,err,norm


def run():
    r = Rung(-2,0)
    z,err,_ = moment(1)
    free,mu,mu2 = angular(-2)
    ev,vs = linalg.eigh(free-4*mu-mu2)
    v = vs[:,0]
    dv = r.dw*(vs[:,1:]@((vs[:,1:].T@(-4*mu-2*mu2)@v)/(ev[0]-ev[1:])))
    zd = 2*np.vdot(dv,mu@v).real
    p0 = np.array([1/(8*np.pi),1/(4*np.pi),z/(8*np.pi)])
    m1 = (1-r.eta-r.delta)/(8*np.pi)
    p1 = np.array([m1,(1-r.eta-r.delta/2)/(4*np.pi),m1*z+zd/(8*np.pi)])
    print("synchronous z, slope, quadrature diff",z,zd,err)
    print("eps*(mass,J,Pz) leading,subleading",p0,p1)
    with (WORK/"bondi.csv").open("w",newline="") as stream:
        out = csv.writer(stream)
        out.writerow("branch eps epsilon_M epsilon_J epsilon_Pz Pz_over_M quadrature_diff angular_norm max_discrepancy_from_smooth_linear_law".split())
        for row in csv.DictReader((R46/"spectrum.csv").open()):
            if int(row["n"]) != 0:
                continue
            e = float(row["eps"])
            actual = complex(float(row["omega_re"]),float(row["omega_im"]))
            for tag,w in (("outgoing",actual),("smooth",(2*np.sqrt(1-e*e)-1j*e*(r.h+e*r.dh))/(2*(1+e)))):
                val,k,er,norm = charges(e,w)
                out.writerow((tag,e,*val,k,er,norm,max(abs(val-p0-e*p1))))


if __name__ == "__main__":
    run()
