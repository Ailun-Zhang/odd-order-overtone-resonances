"""Build figure data for the physical and frozen derivative vertex."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"work"/"matching"))
sys.path.insert(0,str(ROOT/"work"/"scans"))
from leading_cycle import MatchedScalar
from run_scans import ccols, readc, to_csv


def main():
    candidates = {}
    for filename in (ROOT/"data"/"derivative_scans").glob("*_derivative_summary_*.csv"):
        with filename.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                pair = int(row["m"]), float(row["chi"])
                candidates.setdefault(pair,[]).append(row)
    matcher = {m: MatchedScalar(m) for m in {m for m,_ in candidates}}
    output = []
    for (m,a),history in sorted(candidates.items()):
        history.sort(key=lambda r:int(r["degree"]))
        if len(history)<2:
            raise ValueError(f"Need a second resolution for m={m}, a={a}")
        rr, check = history[-1],history[-2]
        eps = float(rr["epsilon"])
        r = readc(rr,"frozen_residue")
        rel = abs(r-readc(check,"frozen_residue"))/abs(r)
        law = matcher[m].calculate(np.log(2*eps))["derivative_frozen_Kres"]
        slug = np.format_float_positional(a,trim="-").replace(".","p")
        output.append({"m":m, "chi":a,"epsilon":eps, "degree":rr["degree"],
                       "second_degree":check["degree"], "degree_change_R_rel":rel,
                       **ccols("frozen_R_num",r),"abs_frozen_R_num":abs(r),
                       **ccols("frozen_Kpole_minus_iR",-1j*r),
                       "matched_real_power":0,**ccols("frozen_R_matched",law),"abs_frozen_R_matched":abs(law),
                       "complex_frozen_R_vs_matched_rel":abs(r-law)/abs(law),
                       "frozen_R_over_gamma1_unit_ratio":rr["frozen_R_over_gamma1"],
                       "physical_z":0,"physical_delta_z":0,"physical_Keff_over_gamma1_unit_ratio":0,
                       "contracted_metric_z_at_physical_re":rr["metric_physical_z_re"],
                       "contracted_metric_z_at_physical_im":rr["metric_physical_z_im"],
                       "metric_to_secant_circle_rel":rr["metric_vs_secant_circle_rel"],
                       "metric_circle_to_secant_diameter_R_rel":rr["metric_vs_secant_residue_rel"],
                       "secant_circle_to_diameter_R_rel":rr["circle_vs_fit_rel"],
                       "metric_physical_residual_over_typical_circle":rr["metric_physical_norm_over_typical_circle"],
                       "samples":f"data/derivative_scans/m{m}_derivative_a{slug}_N{rr['degree']}.csv"})
    to_csv(ROOT/"data"/"derivative_response.csv",output)
    print(f"{len(output)} two-resolution points")


if __name__ == "__main__":
    main()
