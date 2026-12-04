"""Verify free propagation and a generic inhomogeneous RWZ initial-value problem."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from pathlib import Path
import csv

import numpy as np
from threadpoolctl import threadpool_limits

from evolution_td import RWZGrid, W220


DATA = Path(__file__).resolve().parents[1]/"data"


def write(name, rows):
    with (DATA/name).open("w", newline="", encoding="utf-8") as f:
        table = csv.DictWriter(f, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def free(grid, times, method):
    s = -1j*W220
    # sqrt(24)/2 = sqrt(6) converts the linear polar master to spherical strain.
    parent = grid.parent()/np.sqrt(6.)
    u, vel = grid.evolve(times, initial=(parent,s*parent), full=True,
                         velocity=True, method=method)
    target = np.exp(s*times[:,None])*parent
    return u, vel, target, s*target


def manufactured(grid, times):
    x = grid.sigma
    f = np.cos(1.4*x)+.3*np.exp(-4*x)
    fp = -1.4*np.sin(1.4*x)-1.2*np.exp(-4*x)
    fpp = -1.4**2*np.cos(1.4*x)+4.8*np.exp(-4*x)
    s = -1j*(2*W220-W220.conjugate())
    a = grid.p*fpp+grid.pp*fp-grid.vbar*f
    b = 4*grid.b*fp-8*x*f
    c = -grid.mass*f
    def source(t):
        return .01*np.exp(s*t)*(a*t**2+b*(2*t+s*t**2)+c*(2+4*s*t+s*s*t**2))
    u, vel = grid.evolve(times, drive=source, full=True, velocity=True)
    t = times[:, None]
    target = .01*t**2*np.exp(s*t)*f
    target_vel = .01*(2*t+s*t**2)*np.exp(s*t)*f
    return u, vel, target, target_vel


def main():
    rows, strain = [], []
    times = np.linspace(0.,60.,301)
    for n in (16,24,36,48,64,80):
        for ell, parity, test, method in [(2,"even","free","expm"),
                                           (2,"even","free","dop853"),
                                           (6,"even","manufactured","dop853"),
                                           (3,"odd","manufactured","dop853")]:
            grid = RWZGrid(n, ell, parity)
            if test == "free":
                u, vel, target, target_vel = free(grid, times, method)
                if method == "expm":
                    for t, num, ref in zip(times,np.sqrt(6)*u[:,0],np.sqrt(6)*target[:,0]):
                        strain.append(dict(order=n, tau=t, A22_re=num.real, A22_im=num.imag,
                                           expected_re=ref.real, expected_im=ref.imag))
            else:
                u, vel, target, target_vel = manufactured(grid, times)
            rows.append(dict(test=test, order=n, ell=ell, parity=parity, method=method,
                             t_min=times[0],t_max=times[-1],samples=len(times),
                             scri_abs_max=np.max(abs(u[:,0]-target[:,0])),
                             horizon_abs_max=np.max(abs(u[:,-1]-target[:,-1])),
                             field_abs_max=np.max(abs(u-target)),
                             velocity_abs_max=np.max(abs(vel-target_vel))))
    write("linear_td_validation.csv", rows)
    write("linear_td_strain.csv", strain)
    print("fine-grid checks",[(r["ell"],r["method"],r["field_abs_max"]) for r in rows[-4:]])


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
