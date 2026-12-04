"""Forced/homogeneous time shooting, with exterior scaling for neutral tones.

For a driven exponential and zero initial state, the retarded first-order
state at T obeys Y(T) = (exp(sT) I - P(T)) a, where P is the homogeneous
time propagator and (a_u,a_v)=(U,s U).  We march both with an augmented
matrix exponential and solve this *temporal* matching system.  Its exact
algebraic equivalence to the semidiscrete resolvent is important.  For the
on-cut neutral exponential, the median of two complex contours explicitly
selects a continuation; no single real waveform measures the two lips.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from functools import lru_cache

import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits

from evolution_td import cheb_grid
from quadratic_td_sources import CHANNELS, DATA, driving_frequency, rhs_and_observable


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def cc(key, value):
    return {key+"_re": value.real, key+"_im": value.imag}


@lru_cache(maxsize=4)
def contour_generator(ell, order, angle):
    # r = 2 + 2 a(1-t)/t.  The sign of angle labels the r contour.
    t, d = cheb_grid(order)
    a = np.exp(1j*np.deg2rad(angle))
    den = a+(1-a)*t
    x = t/den
    jac = den**2/a  # dt/dsigma
    dx = jac[:,None]*d
    ddx = (jac**2)[:,None]*(d@d)+(jac*2*den*(1-a)/a)[:,None]*d
    p = x*x*(1-x)
    b = 1-2*x*x
    if ell % 2:
        potential = ell*(ell+1)-3*x
    else:
        lam = (ell-1)*(ell+2)/2
        potential = (2*lam**2*(lam+1)+3*lam**2*x+4.5*lam*x*x+2.25*x**3)/(lam+1.5*x)**2
    mass = 16*(1+x)
    k = (p[:,None]*ddx+(2*x-3*x*x)[:,None]*dx-np.diag(potential))/mass[:,None]
    c = (4*b[:,None]*dx-np.diag(8*x))/mass[:,None]
    n = order+1
    return x, mass, np.block([[np.zeros((n,n)), np.eye(n)], [k, c]])


def shoot(ell, m, order, angle, duration, depth=1200):
    x, mass, gen = contour_generator(ell, order, angle)
    shape, tt0, tt1 = rhs_and_observable(ell, m, x, depth)
    s = -1j*driving_frequency(m)
    n = len(x)
    # Last column is a genuinely retarded, zero-ID driven evolution.
    # Other columns are unit-vector homogeneous evolutions.
    augmented = np.pad(gen, ((0,1),(0,1)))
    augmented[n:2*n,-1], augmented[-1,-1] = -shape/mass, s
    with threadpool_limits(limits=1, user_api="blas"):
        prop = linalg.expm(augmented*duration)
        response = prop[:-1,-1]
        echo = np.exp(s*duration)*np.eye(2*n)-prop[:-1,:-1]
        state = linalg.solve(echo, response, assume_a="gen")
        cond = np.linalg.cond(echo)
    u, v = state[:n], state[n:]
    defect = np.max(abs(v-s*u))
    residual = np.linalg.norm(echo@state-response)/max(np.linalg.norm(response), 1e-300)
    row = dict(ell=ell, m=m, N=order, r_angle_deg=angle, duration_M=duration,
               depth=depth, **cc("master_scri",u[0]), **cc("master_horizon",u[-1]),
               **cc("strain",tt0+tt1*u[0]), echo_condition=cond,
               max_v_minus_su=defect, relative_time_matching_residual=residual)
    return row, x, u


def main():
    rows = []
    medians = []
    for ell, m in CHANNELS:
        for order in (40, 56, 72, 96):
            angle = 0 if m else 93
            for ang in ((angle,) if m or order not in (56,96) else (91.5,angle,94.5)):
                durations = {40:(.075,), 56:(.035,.12), 72:(.075,), 96:(.005,.01)}
                for dt in durations[order]:
                    pair = []
                    for signed in ((ang,) if m else (ang,-ang)):
                        row, _, _ = shoot(ell,m,order,signed,dt)
                        rows.append(row)
                        pair.append(row)
                    median = dict(ell=ell,m=m,N=order,r_abs_angle_deg=ang,duration_M=dt)
                    for key in ("master_scri","master_horizon","strain"):
                        values = [complex(h[key+"_re"],h[key+"_im"]) for h in pair]
                        median.update(cc(key, sum(values)/len(values)))
                        median.update(cc("upper_r_"+key, values[0]))
                        median.update(cc("lower_r_"+key, values[-1]))
                    medians.append(median)
        print("channel",ell,m,"last",medians[-1],flush=True)
    write_csv(DATA/"quad_td_time_shooting.csv", rows)
    write_csv(DATA/"quad_td_projected_endpoints.csv", medians)


if __name__ == "__main__":
    main()
