"""Prepare mode-pure 2nd-order initial data on the real physical grid in time.

At each real grid resolution we fit complete zero-data retarded field
snapshots against free time propagators.  At the endpoints we impose only
the scri and horizon amplitudes determined by the independent time-shooting
probes. The neutral choice is the arithmetic median of the two continuations.
We test the resulting mode preparation by evolving the real PDE once more
and comparing every radial node and both time derivatives against the target.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv

import numpy as np
from scipy import linalg
from threadpoolctl import threadpool_limits

from evolution_td import RWZGrid
from quadratic_td_shoot import cc, write_csv
from quadratic_td_sources import CHANNELS, DATA, driving_frequency, rhs_and_observable


def endpoints(ell, m):
    with (DATA/"quad_td_projected_endpoints.csv").open(newline="") as stream:
        table = list(csv.DictReader(stream))
    # Longest real time-march at moderate N for 44, pair of well resolved
    # contour scales and time intervals at N=96 for the neutral medians.
    rows = [r for r in table if (int(r["ell"]),int(r["m"]))==(ell,m)
            and int(r["N"])==(56 if m else 96)
            and (not m or float(r["duration_M"])==.035)]
    if not rows:
        raise ValueError("No qualifying endpoint runs")
    return np.array([np.mean([complex(float(r[k+"_re"]),float(r[k+"_im"])) for r in rows])
                     for k in ("master_scri","master_horizon")])


def prepare(g, s, bounds, times, raw_field):
    n=len(g.sigma)
    iv = np.vstack((np.eye(n),s*np.eye(n)))
    lhs, rhs = [], []
    with threadpool_limits(limits=1, user_api="blas"):
        for t in (1.,2.,4.,6.):
            P = linalg.expm(g.generator*t)
            design = np.exp(s*t)*np.eye(n)-P[:n]@iv
            response = raw_field[np.argmin(abs(times-t))]
            lhs.append(design[:,1:-1])
            rhs.append(response-design[:,(0,-1)]@bounds)
        mat, obs = np.vstack(lhs), np.concatenate(rhs)
        mid, _, rank, singular = np.linalg.lstsq(mat,obs,rcond=5e-14)
    u = np.r_[bounds[0],mid,bounds[-1]]
    return u, np.max(abs(mat@mid-obs)), singular[0]/singular[-1], rank


def main():
    diagnostics = []
    for N in (64,80):
        with np.load(DATA/f"quad_td_retarded_fields_N{N}.npz") as raw:
            times = raw["t"]
            outputs = {"sigma":raw["sigma"],"t":times}
            for l,m in CHANNELS:
                g = RWZGrid(N,l,"odd" if l%2 else "even")
                R,tt0,tt1 = rhs_and_observable(l,m,g.sigma)
                s = -1j*driving_frequency(m)
                u,misfit,cond,rank = prepare(g,s,endpoints(l,m),times,raw[f"master_{l}{m}"])
                U,V = g.evolve(times,initial=(u,s*u),drive=(R,s),full=True,velocity=True)
                target = np.exp(s*times[:,None])*u
                err = abs(U-target)
                h = tt0*np.exp(s*times)+tt1*U[:,0]
                outputs.update({f"u0_{l}{m}":u,f"master_{l}{m}":U,
                                f"velocity_{l}{m}":V,f"strain_{l}{m}":h})
                diagnostics.append(dict(N=N,ell=l,m=m,constrained_time_fit_residual=misfit,
                        condition=cond,rank=rank,max_grid_error_to_80M=err.max(),
                        max_velocity_error_to_80M=abs(V-s*target).max(),
                        max_scri_error_to_80M=err[:,0].max(),
                        max_grid_error_to_40M=err[times<=40].max(),
                        max_horizon_error_to_80M=err[:,-1].max(),
                        **cc("recovered_initial_strain",h[0])))
                print(diagnostics[-1],flush=True)
        np.savez_compressed(DATA/f"quad_td_prepared_fields_N{N}.npz",**outputs)
    write_csv(DATA/"quad_td_prepared_checks.csv",diagnostics)


if __name__ == "__main__":
    main()
