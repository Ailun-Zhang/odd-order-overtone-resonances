'Schwarzschild signed radial derivative and peak-normalization checks.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from numpy.polynomial import chebyshev as cheb
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "numerical"))
from kerr_scalar import Solver
from precision_cf import root
from eikonal_laws import constants


def load_poles():
    with (HERE.parent / "data/numeric_residues.csv").open() as stream:
        return {int(row["ell"]): [complex(float(row[f"omega{n}_re"]), float(row[f"omega{n}_im"]))
                                  for n in (0, 1)] for row in csv.DictReader(stream)
                if float(row["chi"]) == 0}


def derivative_rhs(solver):
    # x=1-2/r=(1+xi)/2;  d/dr_* = x(1-x)^2 d/dxi.
    # h_*'=dH/dr_*=-1+4x-2x^2;  f/r=x(1-x)/2.
    x = np.array([.5, .5])
    ox = np.array([.5, -.5])
    mul, add = cheb.chebmul, cheb.chebadd
    Hstar = add(add([-1.], 4*x), -2*mul(x, x))
    u = solver.u0_coeff
    cube = mul(mul(u, u), u.conjugate())
    differentiated = mul(mul(x, mul(ox, ox)), cheb.chebder(cube))
    prefactor = add(1j * solver.omega_c * Hstar, -1.5 * mul(x, ox))
    return solver.proj0[0] * solver.convert_rhs(add(differentiated, mul(prefactor, cube)))


def residue(solver, rhs, pole):
    q = 0.035 * np.exp(2j * np.pi * np.arange(32) / 32)
    centers = pole + (.11 + .17j)*.035 + q
    return np.mean([shift*np.sum(spsolve(solver.operator(w), rhs))
                    for shift, w in zip(q, centers)])


def check(ell, poles, degree, const):
    L = ell + .5
    sol = Solver(0., degree, ell, angular_size=12, poles=poles)
    C = float(sol.proj0[0].real)
    rhs = derivative_rhs(sol)
    rho, gam = float(const["rho"]), float(const["gamma"])
    H = 3 + 4*np.log(3.)
    tprime = rho * np.exp(gam*H)
    coeff3 = (46*np.sqrt(3.)-79)/(243*rho*rho)
    predictions = [float(const["R0"]/const["angular"]) * C/L
                   * (-8/27 + 1/(54*np.sqrt(3.)))/3, 1j*C/54, 1j*C*coeff3/54]
    ratio_coeffs = [sol.u0_coeff, sol.mode_coeff(poles[1])]
    # xi=1-4/r; dxidr=4/r^2. Convert the ratio back to the t slice.
    values = [cheb.chebval(-1/3, c) for c in ratio_coeffs]
    dr = [4/9 * cheb.chebval(-1/3, cheb.chebder(c)) for c in ratio_coeffs]
    omega_gap = poles[1] - poles[0]
    peak_deriv = np.exp(1j*omega_gap*H) * (
        dr[1]/values[0] - values[1]*dr[0]/values[0]**2 + 1j*omega_gap*values[1]/(3*values[0]))
    out = dict(ell=ell, L=L, degree=degree, C=C, peak_dr_ratio_re=peak_deriv.real,
               peak_dr_ratio_im=peak_deriv.imag, peak_dr_WKB=tprime,
               sqrtL_peak_dy_abs=np.sqrt(3.)*abs(peak_deriv), sqrtL_peak_dy_WKB=np.sqrt(3.)*tprime)
    for n, w, pred in zip((0, 1, 3), poles, predictions):
        value = residue(sol, rhs, w)
        out.update({f"R{n}d_re":value.real, f"R{n}d_im":value.imag,
                    f"R{n}d_pred_re":np.real(pred),f"R{n}d_pred_im":np.imag(pred),
                    f"R{n}d_relative_error":abs(value-pred)/abs(pred)})
    return out


def main():
    parents = load_poles()
    const = constants(0)
    result = []
    for ell in (16, 32, 64, 128, 256, 512):
        seed = (ell + .5 - 3.5j) / np.sqrt(27)
        third = root(ell, 0., 3, seed, digits=75, depth=max(720, 3*ell+160), angular_size=12)
        poles = [*parents[ell], complex(third)]
        for degree in (max(96, ell+64), max(160, int(1.6*ell+80))):
            result.append(check(ell, poles, degree, const))
    with (HERE.parent / "data/peak_and_derivative.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=result[0].keys())
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
