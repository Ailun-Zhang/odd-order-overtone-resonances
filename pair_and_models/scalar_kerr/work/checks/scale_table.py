"""One row per full-Kerr epsilon and family, with leading match and equal-phase exponents."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"work"/"matching"))
sys.path.insert(0,str(ROOT/"work"/"scans"))
from leading_cycle import MatchedScalar
from run_scans import ccols, readc, to_csv


def make_family(m):
    path = ROOT/"data"/f"matched_multidomain_l{m}m{m}.csv"
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            groups.setdefault(float(row["epsilon"]),[]).append(row)
    selections = {}
    delta = MatchedScalar(m).delta
    for eps, rows in groups.items():
        rows.sort(key=lambda r:int(r["degree_subdomain"]))
        if len(rows)<2:
            raise ValueError(f"Missing resolution at epsilon={eps}, m={m}")
        hi,lo = rows[-1],rows[-2]
        gamma = -float(hi["nu1_im"])*eps/(2*(1+eps))
        out = dict(m=m,epsilon=eps,one_minus_chi=float(hi["one_minus_chi"]),
                   phase=float(hi["phase_mod_2pi"]),gamma1=gamma,
                   degree=hi["degree_subdomain"],second_degree=lo["degree_subdomain"],
                   matched_R_real_exponent=0)
        for key, label, predicted in [
            ("R","Kpole","R_matched"),
            ("physical_delta_z","Keff","delta_z_matched"),
            ("derivative_frozen_R","Kpole_derivative_frozen","derivative_frozen_matched")]:
            value,ref = -1j*readc(hi,key),-1j*readc(hi,predicted)
            out.update(ccols(label,value))
            out.update(ccols(label+"_matched",ref))
            out["abs_"+label],out["abs_"+label+"_matched"] = abs(value), abs(ref)
            out[label+"_rel_complex_match_error"] = abs(value-ref)/abs(ref)
            out[label+"_two_degrees_rel_change"] = abs(value+1j*readc(lo,key))/abs(value)
            out[label+"_over_gamma1"] = abs(value)/gamma
        r,dz = readc(hi,"R"),readc(hi,"physical_delta_z")
        out["pole_fraction"] = abs(r)/(abs(r)+abs(dz-r))
        out["Keff_derivative_physical"] = 0
        out["Keff_derivative_physical_over_gamma1"] = 0
        selections[eps] = out
    for eps,out in selections.items():
        # Compare the finer-epsilon value to the point one period before it.
        target = eps*math.exp(math.pi/delta)
        other = min(selections,key=lambda e:abs(math.log(e/target)))
        if abs(math.log(other/target))>1e-8:
            continue
        past = selections[other]
        out["previous_same_phase_epsilon"] = other
        for lab in ["abs_Kpole","abs_Keff","abs_Kpole_derivative_frozen","Kpole_over_gamma1","Keff_over_gamma1"]:
            out[lab+"_same_phase_exponent"] = math.log(out[lab]/past[lab])/math.log(eps/other)
    return sorted(selections.values(),key=lambda r:-r["epsilon"])


if __name__ == "__main__":
    rows=make_family(2)+make_family(3)
    to_csv(ROOT/"data"/"deep_residue_scaling.csv",rows)
    for m in (2,3):
        paired=[r for r in rows if r["m"]==m and "previous_same_phase_epsilon" in r]
        print(m,len(paired), {k:(min(r[k] for r in paired),max(r[k] for r in paired))
                              for k in paired[0] if k.endswith("_same_phase_exponent")})
