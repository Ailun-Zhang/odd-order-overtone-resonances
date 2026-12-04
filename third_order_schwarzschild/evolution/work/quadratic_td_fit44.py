"""Window-fit both 44 master endpoints and full profiles from retarded histories.

All fits consume the zero-ID fields alone. No modal time-shooting endpoint
or frequency-domain response is consulted.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
from threadpoolctl import threadpool_limits

from quadratic_td_run import fit, qnms
from quadratic_td_shoot import cc, write_csv
from quadratic_td_sources import DATA, driving_frequency


def center(values):
    return np.median(values.real,axis=0)+1j*np.median(values.imag,axis=0)


def main():
    s = -1j*driving_frequency(4)
    poles = qnms(4)
    rows = []
    both = []
    with threadpool_limits(limits=1,user_api="blas"):
        for N in (64,80):
            with np.load(DATA/f"quad_td_retarded_fields_N{N}.npz") as data:
                times, sig, U = data["t"],data["sigma"],data["master_44"]
            estimates = []
            for start in (10,12,14,16,18,20):
                for length in (34,48):
                    for n_pair in (3,4,5):
                        for n_tail in (2,3):
                            amp, res, cond = fit(times,U,s,poles,start,start+length,n_pair,n_tail)
                            estimates.append(amp)
                            both.append(amp[[0,-1]])
                            rows.append(dict(N=N,start_M=start,end_M=start+length,
                                             qnm_pairs=n_pair,tail_columns=n_tail,
                                             **cc("master_scri",amp[0]),**cc("master_horizon",amp[-1]),
                                             scri_rel_residual=res[0],horizon_rel_residual=res[-1],
                                             normalized_design_condition=cond))
            amps = np.array(estimates)
            mid = center(amps)
            np.savez_compressed(DATA/f"quad_td_direct44_profile_N{N}.npz",sigma=sig,master=mid,
                                max_abs_spread=np.max(abs(amps-mid),axis=0))
    write_csv(DATA/"quad_td_direct44_endpoint_fits.csv",rows)
    both = np.array(both)
    mid = center(both)
    summary = []
    for j,name in enumerate(("scri","horizon")):
        diff = both[:,j]-mid[j]
        summary.append(dict(endpoint=name,**cc("master",mid[j]),max_abs_deviation=max(abs(diff)),
                            max_real_deviation=max(abs(diff.real)),max_imag_deviation=max(abs(diff.imag)),
                            matched_resolution_spread=max(abs(both[:72,j]-both[72:,j])),n_fits=len(diff)))
    print(summary,flush=True)
    write_csv(DATA/"quad_td_direct44_endpoint_summary.csv",summary)


if __name__ == "__main__":
    main()
