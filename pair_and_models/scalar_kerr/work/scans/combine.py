'Extract physical responses, pole selectivity and matched-limit checks from raw scans.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from functools import lru_cache
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from run_scans import DATA as PROFILES, ROOT, analyze, ccols, readc, rel, to_csv
import numpy as np

sys.path.insert(0,str(ROOT / "work" / "matching"))
from leading_cycle import MatchedScalar

DATA = ROOT / "data"


@lru_cache
def match(m):
    return MatchedScalar(m)


def load_profile(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    phys = next(r for r in rows if r["sample"] == "physical")
    if "independent_spectral_pole_re" not in phys:
        raise ValueError(f"Profile lacks an independent pole check: {path}")
    targets = sorted({int(row["n"]) for row in rows if row["sample"] == "diameter"})
    return phys, {n:analyze(rows,n)[1] for n in targets}, {int(r["n"]):readc(r,"pole") for r in rows}


def comparisons(fine,coarse):
    out = {}
    for key, lab in [("residue","R"),("z","z_physical"),("regular_at_physical","regular")]:
        if key+"_re" in fine:
            new, old = readc(fine,key),readc(coarse,key)
            out["two_radial_"+lab+"_rel"] = rel(new-old,new)
    return out


def combine():
    catalog = {}
    all_resolutions = []
    for path in PROFILES.glob("*_phi3_*.csv"):
        phys, poles, frequencies = load_profile(path)
        m, a, radial = int(phys["m"]), float(phys["a"]), int(phys["radial_N"])
        families = catalog.setdefault((m,a),{})
        for n, fit in poles.items():
            item = {"m":m,"a":a,"epsilon":float(phys["epsilon"]),"n":n,"radial_N":radial,
                    "radial_coordinate":phys.get("radial_coordinate","leaver_x"),
                    "samples_csv":str(path.relative_to(ROOT)).replace(chr(92),"/"),
                    **ccols("omega_n",frequencies[n]),**ccols("omega_c",readc(phys,"omega")),**fit}
            families.setdefault(n,[]).append(item)
            all_resolutions.append(item)
    phys_rows, neighbors, matched = [], [], []
    for (m,a), families in sorted(catalog.items()):
        chosen = {}
        for n, history in families.items():
            records = list(history)
            preferred = next((coord for coord in ("multidomain_p","balanced_y_natural","balanced_y","leaver_x")
                              if sum(r["radial_coordinate"]==coord for r in records)>=2), "leaver_x")
            history = sorted((r for r in records if r["radial_coordinate"]==preferred),key=lambda r:r["radial_N"])
            if len(history)<2:
                print(f"Pending second radial degree for m={m}, a={a:.13g}, n={n}", flush=True)
                continue
            fine,coarse = history[-1],history[-2]
            chosen[n] = {**fine,"coarse_radial_N":coarse["radial_N"],**comparisons(fine,coarse)}
            # A cross-coordinate discrepancy monitors two representations, which
            # can have very different conditioning close to the extremal limit.
            alternate = sorted((r for r in records if r["radial_coordinate"]!=preferred),
                               key=lambda r:(r["radial_coordinate"]=="balanced_y_natural",r["radial_coordinate"]=="balanced_y", r["radial_N"]))
            if alternate:
                chosen[n]["comparison_coordinate"] = alternate[-1]["radial_coordinate"]
                chosen[n]["comparison_radial_N"] = alternate[-1]["radial_N"]
                for key,val in comparisons(fine,alternate[-1]).items():
                    chosen[n][key.replace("two_radial_","cross_coordinate_")] = val
        if 1 not in chosen:
            continue
        c = chosen[1]
        gamma = -readc(c,"omega_n").imag
        eps = c["epsilon"]
        delta = readc(c,"delta")
        c["normalized_detuning"] = abs(delta)/gamma
        c["gamma1"] = gamma
        for name,expression in [("abs_K_over_gamma1",c["abs_residue"]/gamma),
                                ("abs_Keff_over_gamma1",c["abs_delta_z"]/gamma)]:
            c["epsilon_times_"+name] = eps * expression
        if 0 in chosen and 2 in chosen:
            drive = readc(c,"omega_c")
            g = readc(c,"regular_at_physical")
            side = [readc(chosen[n],"residue")/(drive-readc(chosen[n],"omega_n")) for n in (0,2)]
            c.update(ccols("fundamental_pole_at_physical",side[0]))
            c.update(ccols("second_overtone_pole_at_physical",side[1]))
            c["regular_minus_fundamental_over_abs_regular"] = rel(g-side[0],g)
            c["regular_minus_n0_n2_over_abs_regular"] = rel(g-side[0]-side[1],g)
        phys_rows.append(c)
        for n, record in sorted(chosen.items()):
            if not ({0,2}&chosen.keys()):
                continue
            neighbors.append({key:record[key] for key in ("m","a","epsilon","n","radial_N","coarse_radial_N",
                        "samples_csv","omega_n_re","omega_n_im","residue_re","residue_im","abs_residue",
                        "physical_distance_from_pole","abs_pole_at_physical","spectral_minus_cf_abs",
                        "circle_diameter_residue_rel","order_window_residue_max_rel","two_radial_R_rel")}
                      | {"detuning_over_local_gamma":record["physical_distance_from_pole"]/(-readc(record,"omega_n").imag),
                         "pole_magnitude_vs_n1":record["abs_pole_at_physical"]/c["abs_pole_at_physical"]})
        if a<.9:
            continue
        law=match(m)
        calc=law.calculate(np.log(2*eps))
        target, physical=calc["Kres"],calc["physical_delta_z"]
        r_num, dz_num=readc(c,"residue"),readc(c,"delta_z")
        matched.append({"m":m,"a":a,"epsilon":eps,"radial_N":c["radial_N"],"coarse_radial_N":c["coarse_radial_N"],
            "radial_coordinate":c["radial_coordinate"],"delta_weight":law.delta,"phase_mod_2pi":(-2*law.delta*np.log(2*eps))%(2*np.pi),"analytic_real_exponent":0,
            **ccols("R_num",r_num),"abs_R_num":abs(r_num),**ccols("R_matched",target),"abs_R_matched":abs(target),
            "complex_R_error_over_matched":rel(r_num-target,target),"abs_R_error_over_matched":rel(abs(r_num)-abs(target),target),
            **ccols("delta_z_num",dz_num),"abs_delta_z_num":abs(dz_num),
            **ccols("delta_z_matched",physical),"abs_delta_z_matched":abs(physical),
            "complex_delta_z_error_over_matched":rel(dz_num-physical,physical),
            "abs_K_over_gamma1_unit_ratio":c["abs_K_over_gamma1_unit_ratio"],
            "abs_Keff_over_gamma1_unit_ratio":c["abs_Keff_over_gamma1_unit_ratio"],
            "epsilon_times_abs_K_over_gamma1":eps*abs(r_num)/gamma,
            "matched_epsilon_times_abs_K_over_gamma1":2*abs(target)/(-calc["nu1"].imag),
            "epsilon_times_abs_Keff_over_gamma1":eps*abs(dz_num)/gamma,
            "matched_epsilon_times_abs_Keff_over_gamma1":2*abs(physical)/(-calc["nu1"].imag),
            "two_radial_R_rel":c["two_radial_R_rel"],"two_radial_z_physical_rel":c["two_radial_z_physical_rel"],
            "spectral_minus_cf_abs":c["spectral_minus_cf_abs"],"fit_physical_reconstruction_rel":c["reconstruction_rel_error"],
            "circle_diameter_residue_rel":c["circle_diameter_residue_rel"],"samples_csv":c["samples_csv"]})
    primary_scan = []
    for row in phys_rows:
        with (ROOT/row["samples_csv"]).open(encoding="utf-8",newline="") as f:
            for sample in csv.DictReader(f):
                if int(sample["n"])!=1 or sample["sample"] not in ("physical","diameter"):
                    continue
                primary_scan.append({key:row[key] for key in ("m","a","epsilon","radial_N","radial_coordinate","residue_re","residue_im")} |
                    {key:sample[key] for key in ("sample","coordinate","nearest_pole_spacing","pole_re","pole_im",
                    "omega_re","omega_im","q_re","q_im","z_re","z_im","z_fit_re","z_fit_im","z_regular_fit_re","z_regular_fit_im")})
    to_csv(DATA/"frequency_scans.csv",primary_scan)
    to_csv(DATA/"physical_response.csv",phys_rows)
    to_csv(DATA/"neighboring_poles.csv",neighbors)
    to_csv(DATA/"near_extremal_residues.csv",matched)
    to_csv(DATA/"scan_convergence.csv",sorted(all_resolutions,key=lambda r:(r["m"],r["a"],r["n"],r["radial_N"])))
    return phys_rows,neighbors,matched


if __name__ == "__main__":
    p,n,m = combine()
    print(f"Wrote spin series ({len(p)}), side poles ({len(n)}) and matched comparisons ({len(m)}).")

