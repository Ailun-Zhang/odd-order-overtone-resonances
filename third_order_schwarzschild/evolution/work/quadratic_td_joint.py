"""Joint real initial-value evolution of one linear and eight second fields.

The positive-polarization mode projection of the evolved linear state drives
both the zero-data and mode-prepared sets of four fields at every Runge--Kutta
stage. The negative parent is its physical complex conjugate. The prepared
modal amplitudes and their derivatives are measured from the evolving radial
fields, so a higher-order calculation can also drive its source from these
histories. All masters here are in unit-outgoing-linear-master normalization.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits

from evolution_td import RWZGrid,W220
from quadratic_td_shoot import cc,write_csv
from quadratic_td_sources import CHANNELS,DATA,driving_frequency,rhs_and_observable


def joint(N):
    with np.load(DATA/f"quad_td_prepared_fields_N{N}.npz") as pre:
        times = pre["t"]
        seeds = [pre[f"u0_{l}{m}"] for l,m in CHANNELS]
        prepared = [pre[f"master_{l}{m}"] for l,m in CHANNELS]
    with np.load(DATA/f"quad_td_retarded_fields_N{N}.npz") as ret:
        retarded = [ret[f"master_{l}{m}"] for l,m in CHANNELS]
    grids = [RWZGrid(N,2,"even")] + [RWZGrid(N,l,"odd" if l%2 else "even") for l,m in CHANNELS]
    seeds = [grids[0].parent(),*seeds]
    project = [np.conjugate(u)/np.vdot(u,u).real for u in seeds]
    exp_s = np.array([-1j*W220,*[-1j*driving_frequency(m) for l,m in CHANNELS]])
    forces = [rhs_and_observable(l,m,g.sigma)[0]/g.mass for (l,m),g in zip(CHANNELS,grids[1:])]
    matrices = [g.generator.astype(complex) for g in grids]
    n = N+1
    init = np.array([np.r_[u,s*u] for s,u in zip(exp_s,seeds)])
    init = np.vstack((init,np.zeros((4,2*n),complex)))
    def rhs(t,flat):
        y = flat.reshape((9,2*n))
        out = np.empty_like(y)
        out[0] = matrices[0]@y[0]
        amp = project[0]@y[0,:n]
        factors = (amp**2, abs(amp)**2, abs(amp)**2, abs(amp)**2)
        for k in range(4):
            for idx in (k+1,k+5):
                out[idx] = matrices[k+1]@y[idx]
                out[idx,n:] -= forces[k]*factors[k]
        return out.ravel()
    with threadpool_limits(limits=1,user_api="blas"):
        sol = solve_ivp(rhs,(0,times[-1]),init.ravel(),t_eval=times,method="DOP853",
                        rtol=4e-11,atol=3e-14)
    if not sol.success:
        raise RuntimeError(sol.message)
    states = sol.y.T.reshape((len(times),9,2*n))
    names = ["parent"]+[f"q{l}{m}" for l,m in CHANNELS]
    amplitudes = {}
    diagnostics = []
    for k,name in enumerate(names):
        amp = states[:,k,:n]@project[k]
        vel = states[:,k,n:]@project[k]
        amplitudes[name],amplitudes[name+"_dt"] = amp,vel
        ref = np.exp(exp_s[k]*times)
        diag = dict(N=N,field=name,n_RK_rhs=sol.nfev,
                    max_modal_amp_error=max(abs(amp-ref)),
                    max_radial_projection_defect=np.max(abs(states[:,k,:n]-amp[:,None]*seeds[k])),
                    max_modal_velocity_error=max(abs(vel-exp_s[k]*ref)),
                    max_prepared_vs_expm=0.,max_zero_data_vs_expm=0.)
        if k:
            diag["max_prepared_vs_expm"] = np.max(abs(states[:,k,:n]-prepared[k-1]))
            diag["max_zero_data_vs_expm"] = np.max(abs(states[:,k+4,:n]-retarded[k-1]))
        diagnostics.append(diag)
    rows = []
    for i,t in enumerate(times):
        row = dict(N=N,tau=t)
        for key,series in amplitudes.items():
            row.update(cc(key,series[i]))
        for k,(l,m) in enumerate(CHANNELS):
            row.update(cc(f"zero_master_{l}{m}_scri",states[i,k+5,0]))
        rows.append(row)
    return rows,diagnostics


def main():
    rows,checks=[],[]
    for N in (64,80):
        r,c=joint(N)
        rows.extend(r)
        checks.extend(c)
        print(N, max(h["max_modal_amp_error"] for h in c),
              max(h["max_zero_data_vs_expm"] for h in c),flush=True)
    write_csv(DATA/"quad_td_joint_envelopes.csv",rows)
    write_csv(DATA/"quad_td_joint_checks.csv",checks)


if __name__=="__main__":
    main()
