'Finite-spin, outgoing/ingoing Kerr poles from the radial Teukolsky ODE.\nThe Frobenius recurrence is constructed from the transformed ODE, independently\nof both ladder implementations. The root finder works in the scaled s coordinate.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
from pathlib import Path
import numpy as np
from scipy import linalg, optimize, special

SPIN, M = -2, 2
HERE = Path(__file__).resolve().parent


def angular_matrices(size):
    # Multiplication by u in the normalized (1+u)^2 P_n^(0,4) basis.
    ell = np.arange(2, 3 + size, dtype=float)
    diag = 4 / (ell * (ell + 1))
    j = ell[1:]
    off = (j*j-4) / (j*np.sqrt(4*j*j-1))
    mult = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    spherical = np.diag(ell[:-1]*(ell[:-1]+1) - 2)
    return spherical, mult[:-1, :-1], (mult @ mult)[:-1, :-1]


def constants(size=24):
    free, u, uu = angular_matrices(size)
    values, vectors = linalg.eigh(free-4*u-uu)
    v = vectors[:, 0] * np.sign(vectors[0, 0])
    slope = v @ ((-4*u - 2*uu) @ v)
    delta = np.sqrt(4.75-values[0])
    j = -0.25-delta**2
    f = (7*M-slope)/2 + M*(SPIN**2+M**2)/j
    # L2(du)-normalized Jacobi coefficients.
    return values[0], slope, delta, 1-f/(2*delta), v*np.sqrt((2*np.arange(size)+5)/32)


def pole(eps, n, seed, size, depth):
    spin = np.sqrt(1-eps**2)
    rp, gap = 1+eps, 2*eps
    kap = eps/(2*rp)
    free, u, uu = angular_matrices(size)
    j = np.arange(depth+1)

    def residual(h):
        w = M*spin/(2*rp)-1j*kap*h
        c = spin*w
        vals = linalg.eigvals(free-4*c*u-c*c*uu)
        A = vals[np.argmin(np.abs(vals-0.54))]
        lam = A+c*c-2*M*c
        # R = exp(i omega r) (r-r_-)^q z^rho f(z), z=(r-r_+)/(r-r_-).
        rho, q = -SPIN-h/2, -1-2*SPIN+2j*w
        b0 = 1+SPIN+2*rho
        b1 = -2-4*rho+2j*w*gap+2*q
        b2 = 1-SPIN+2*rho-2*q

        def constant(z):
            dr = gap*z/(1-z)
            r = rp+dr
            delta_r = gap**2*z/(1-z)**2
            k = -1j*eps*h + w*dr*(2*rp+dr)
            v = (k*k-2j*SPIN*(r-1)*k)/delta_r+4j*SPIN*w*r-lam
            logd = 1j*w*gap/(1-z)**2+rho/z+q/(1-z)
            logdd = 2j*w*gap/(1-z)**3-rho/z**2+q/(1-z)**2
            return z*(1-z)**2*(logd**2+logdd)+(1-z)*(SPIN+1+(SPIN-1)*z)*logd+v

        ca, cb = constant(-0.5), constant(0.5)
        c0, c1 = (ca+cb)/2, cb-ca
        assert abs(constant(0.25)-c0-0.25*c1) < 3e-10
        upper = (j+1)*(j+b0)
        mid = -2*j*(j-1)+j*b1+c0
        lower = (j-1)*(j-2+b2)+c1
        # Schur complement at the overtone index, with two tail cutoffs.
        tail = 1.0+0j
        for k in range(depth, n, -1):
            tail = -lower[k]/(mid[k]+upper[k]*tail)
        left = 0j
        for k in range(n):
            left = -upper[k]/(mid[k]+lower[k]*left)
        return mid[n]+left*lower[n]+tail*upper[n]

    root = optimize.newton(residual, seed, x1=seed+1.e-4*(1+1j), tol=1e-12)
    return root, M*spin/(2*rp)-1j*kap*root, abs(residual(root))


def reflected(eps, delta, n):
    # First order in the outgoing far connection, in h_a=sqrt((1-chi)/2) units.
    spin = np.sqrt(1-eps*eps)
    xa = eps**2/(1+spin)
    logc = -np.pi*delta-2j*delta*np.log(M)-1j*delta*np.log(8*xa)
    lg = special.loggamma
    logc += 2*(lg(2j*delta)-lg(-2j*delta))
    for sign in (-1, 1):
        arg = 0.5+sign*SPIN-1j*M
        logc += lg(arg-1j*delta)-lg(arg+1j*delta)
    bn = 1j*np.exp(logc-lg(2j*delta))
    for k in range(1, n+1):
        bn *= (k-2j*delta)/k
    return 1j*bn*np.sqrt(xa/2)/(eps/(2*(1+eps)))


if __name__ == "__main__":
    A, Ap, delta, eta, _ = constants()
    print(f"A={A:.15g} Ap={Ap:.15g} delta={delta:.15g} eta={eta:.15g}", flush=True)
    with (HERE/"spectrum.csv").open("w", newline="") as stream:
        out = csv.writer(stream)
        out.writerow("eps n omega_re omega_im s_re s_im raw_error subtracted_error subtracted_over_eps2 effective_eta_re effective_eta_im cutoff_change_s CF_residual".split())
        for eps in (0.04, 0.02, 0.01, 0.005):
            for n in (0, 1, 2):
                base = n+0.5-1j*delta
                pred = base*(1+eps*eta)+1j*M
                coarse, _, _ = pole(eps, n, pred, 14, int(52/eps))
                fine, w, cf = pole(eps, n, coarse, 21, int(105/eps))
                diff = fine-pred
                sub = diff-reflected(eps,delta,n)
                effective = eta+sub/(eps*base)
                out.writerow((eps,n,w.real,w.imag,fine.real,fine.imag,abs(diff),abs(sub),abs(sub)/eps**2,effective.real,effective.imag,abs(coarse-fine),cf))
                print(f"{eps:.3f} {n} w={w:.13g} |s-pred|={abs(diff):.4g} sub/e^2={abs(sub)/eps**2:.5f} eta_eff={effective:.7f} dcut={abs(coarse-fine):.1e}", flush=True)
                assert abs(coarse-fine) < 1e-8 and cf < 1e-9

