"""Angular Bondi constraint and its flux (null memory) term, current minus final.

All dimensionful numerical columns strip |A|^2 exp(-2 gamma u) and multiply
by epsilon. The L rows are angular *averages* against P_L, not Y_L0 coefficients.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import sys
import csv
from pathlib import Path

import numpy as np
from scipy import linalg, special

HERE = Path(__file__).resolve().parent
TRACKS = HERE.parents[1]
sys.path.insert(0,str((_RELEASE_ROOT / 'near_horizon/projection')/"work"))
from radial import angular


def coefficients(c, size):
    f, x, x2 = angular(-2, size)
    ev, vectors = linalg.eig(f-4*c*x-c*c*x2)
    v = vectors[:, np.argmin(ev.real)]
    return v*(np.exp(-1j*np.angle(v[0]))/np.linalg.norm(v))


def polar(u, coeff):
    """sqrt(2pi) S, with integral |polar|^2 dmu=1."""
    return (1+u)**2*sum(z*np.sqrt((2*j+5)/32)*special.eval_jacobi(j,0,4,u)
                         for j,z in enumerate(coeff))


def moments(c,size,order,lmax):
    coef = coefficients(c,size)
    u,wt = special.roots_legendre(order)
    density = wt*abs(polar(u,coef))**2
    vals = np.array([density@special.eval_legendre(l,u) for l in range(lmax+1)])
    # Independent integration by polynomial multiplication in a padded basis.
    padded = np.zeros(size+lmax+1,complex)
    padded[:size] = coef
    x = angular(-2,len(padded))[1]
    prev, curr = padded, x@padded
    mat = [np.vdot(padded, prev).real,np.vdot(padded,curr).real]
    for l in range(1,lmax):
        prev,curr = curr, ((2*l+1)*(x@curr)-l*prev)/(l+1)
        mat.append(np.vdot(padded,curr).real)
    return vals, coef, max(abs(vals-mat))


def flux_shear(mu, coeff, moments):
    # Unit remaining energy. Axisymmetric plus polarization in the theta basis.
    spectral = 0.
    for l in range(2,len(moments)):
        eigen = (l-1)*l*(l+1)*(l+2)
        spectral -= 4*(2*l+1)/eigen*moments[l]*special.lpmv(2,l,mu)
    # Retarded flat wave-zone TT kernel in polar coordinates around the observer.
    v, w = special.roots_legendre(50)
    az = np.arange(80)*2*np.pi/80
    uz = v[:,None]*mu-np.sqrt((1-v[:,None]**2)*(1-mu**2))*np.cos(az)
    val = -2*w@((1+v)*np.mean(abs(polar(uz,coeff))**2*np.cos(2*az),axis=1))
    return spectral,val


def main():
    with ((_RELEASE_ROOT / 'near_horizon/flux')/"data"/"spectrum.csv").open() as f:
        rows = list(csv.DictReader(f))
    samples = [("smooth",0.,1.,1/(8*np.pi))]
    for row in rows:
        eps = float(row["epsilon"])
        w = complex(float(row["w0_re"]),float(row["w0_im"]))
        samples.append(("outgoing",eps,np.sqrt(1-eps*eps)*w,eps*abs(w)**2/(-32*np.pi*w.imag)))
    with (HERE/"bondi_sky.csv").open("w",newline="") as f, (HERE/"bondi_shear.csv").open("w",newline="") as sf:
        table,stable = csv.writer(f),csv.writer(sf)
        table.writerow("branch eps L P_L_average epsilon_aspect_moment operator_error cutoff_change".split())
        stable.writerow("branch eps cos_theta epsilon_null_strain harmonic_kernel_difference".split())
        for tag,e,c,energy in samples:
            vals, coeff,err = moments(c,26,76,16)
            coarse,_,_ = moments(c,18,54,16)
            for l,val in enumerate(vals):
                table.writerow((tag,e,l,val,energy*val,err,abs(coarse[l]-val)))
            for mu in (-.4,0.,.35,.8):
                v,direct = flux_shear(mu,coeff,vals)
                stable.writerow((tag,e,mu,energy*v,energy*abs(direct-v)))
                assert energy*abs(v-direct) < 9e-13
            if e in (0.,.01,.001,.0001):
                print(tag,e,"ratios",vals[:7],"eps E",energy,"quadrupole",energy*vals[2],
                      "eps null strain at equator",energy*flux_shear(0.,coeff,vals)[0],"matrix error",err)


if __name__ == "__main__":
    main()
