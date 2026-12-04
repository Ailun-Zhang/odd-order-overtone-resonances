"""Rebuild the primary real-time result and compare its 15 fits to the delivery CSV."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from full_cascade_fit import one, compact_refit
from measure_cubic import DATA

WORK=Path(__file__).resolve().parent


def run(script,*args):
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
             OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable,"-B",str(WORK/script),*map(str,args)],
                   cwd=WORK.parent,env=env,check=True)


def main(rebuild):
    if rebuild:
        for script in ("quadratic_td_run.py","quadratic_td_fit44.py","evolution_td_cut.py",
                       "evolution_td_cut_select.py","evolution_td_cut_profile_check.py"):
            run(script)
        inputs=("--endpoints",DATA/"linear_td_cut_endpoints_primary_constrained.csv",
                "--lower-order",96,"--close44","--ell",2)
        run("cubic_td_source.py",*inputs,"--order",80,"--tag","_real")
        run("cubic_td_source.py",*inputs,"--order",112,"--tag","_realcheck",
            "--angles",11,"--points",36,"--step",.32,"--scri-cut",.0355,
            "--blend-half-width",.004,"--rho",.022)
        for order,base,tag in ((96,80,"_real96"),(112,112,"_real112source")):
            source=f"cubic_td_source_22_N{base}"+("_real" if base==80 else "_realcheck")+".npz"
            run("causal_cascade_run.py","--base","real","--base-file",source,
                "--N",order,"--dt",.1,"--cut",.012,"--degree",6,"--tag",tag)
    if rebuild:
        fits = one(DATA/"causal_cascade_wave_real112source.npz", DATA/"causal_cascade_wave_real96.npz")
    else:
        fits = compact_refit(DATA/"refit_series.npz")
    rows = pd.DataFrame(fits)
    pick=rows[(rows.model=="free_exchange_amplitudes")&(rows["filter"]=="ridge")&
              (rows.degree==16)&rows.start_M.between(8,16)].sort_values(["start_M","span_M"])
    if len(pick)!=15 or (pick["rank"]!=pick.ncol).any():
        raise ArithmeticError("Primary fits are missing or rank deficient")
    ref=pd.read_csv(DATA/"fits_vs_start.csv")
    ref=ref[ref.selected].sort_values(["start_M","span_M"])
    diff=np.max(abs((pick.z_re.to_numpy()+1j*pick.z_im.to_numpy())-
                    (ref.z_re.to_numpy()+1j*ref.z_im.to_numpy())))
    print(f"Median z = {pick.z_re.median():.10f} {pick.z_im.median():+.10f}i; "
          f"maximum difference across {len(pick)} delivered windows = {diff:.3g}")
    if diff>1e-5:
        raise ArithmeticError("Rebuilt waveform fits differ from the delivery CSV")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--from-coefficients",action="store_true",
                   help="Recalculate lower fields, Einstein drives and cubic histories before fitting.")
    with threadpool_limits(1): main(p.parse_args().from_coefficients)
