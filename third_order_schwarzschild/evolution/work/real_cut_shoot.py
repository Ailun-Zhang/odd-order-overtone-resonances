"""Two-sided continuation of the neutral drive from real-space time-step maps.

The spatial source is held fixed while the temporal frequency is displaced;
the two limits give the two continuations of the physical-frequency source.
No nonlinear solution, endpoint or reference value is an input.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from pathlib import Path
import csv
import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits
from evolution_td import RWZGrid, W220
from quadratic_td_sources import rhs_and_observable

DATA = Path(__file__).resolve().parents[1] / "data"
EPS = np.arange(0.018, 0.149, 0.006)


def shoot(grid, force, rates, step):
    n = len(grid.sigma)
    k = len(rates)
    aug = np.zeros((2*n+k, 2*n+k), complex)
    aug[:2*n,:2*n] = grid.generator
    aug[n:2*n,2*n:] = (-force/grid.mass)[:,None]
    aug[2*n:,2*n:] = np.diag(rates)
    prop = linalg.expm(step*aug)
    homogeneous = prop[:2*n,:2*n]
    tri, basis = linalg.schur(homogeneous, output="complex")
    kicks = basis.conj().T @ prop[:2*n,2*n:]
    endpoints = []
    for j,s in enumerate(rates):
        shifted = -tri.copy()
        shifted.flat[::len(tri)+1] += np.exp(step*s)
        state = linalg.solve_triangular(shifted, kicks[:,j])
        endpoints.append(basis[[0,n-1]] @ state)
    return np.array(endpoints)


def write(name, rows):
    with (DATA/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    rates = 2*W220.imag + 1j*np.r_[-EPS, EPS]
    samples, extrap = [], []
    for ell in (2,3,4):
        for order in (80,112,160,208):
            grid = RWZGrid(order, ell, "odd" if ell%2 else "even")
            force, tt0, tt1 = rhs_and_observable(ell, 0, grid.sigma)
            for step in ((1.5,3.) if order==160 else (1.5,)):
                ends = shoot(grid,force,rates,step)
                for s, (scri,horizon) in zip(rates,ends):
                    samples.append(dict(ell=ell,order=order,step=step,s_im=s.imag,
                                        scri_re=scri.real,scri_im=scri.imag,
                                        horizon_re=horizon.real,horizon_im=horizon.imag))
                for lo,hi in ((.03,.102),(.042,.126),(.054,.144),(.066,.144)):
                    pick = (EPS>=lo-1e-10)&(EPS<=hi+1e-10)
                    for degree in (3,4,5):
                        intercept = []
                        for lip in np.split(ends,2):
                            co = np.polynomial.chebyshev.chebfit(
                                (2*EPS[pick]-lo-hi)/(hi-lo),lip[pick],degree)
                            intercept.append(np.polynomial.chebyshev.chebval(-(lo+hi)/(hi-lo),co))
                        scri,horizon = np.mean(intercept,axis=0)
                        strain = tt0+tt1*scri
                        extrap.append(dict(ell=ell,order=order,step=step,low=lo,high=hi,
                                           degree=degree,scri_re=scri.real,scri_im=scri.imag,
                                           horizon_re=horizon.real,horizon_im=horizon.imag,
                                           strain_re=strain.real,strain_im=strain.imag,
                                           scri_jump=abs(intercept[0][0]-intercept[1][0])))
    write("neutral_real_time_detunings.csv",samples)
    write("neutral_real_time_limits.csv",extrap)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
