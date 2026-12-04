"""Read back the distributed CSVs and independently check normalization and key relationships."""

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
sys.path.insert(0,str(ROOT/"work"/"solver"))
from kerr_scalar import angular


def rows(path):
    with (ROOT/path).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def c(row,name):
    return complex(float(row[name+"_re"]),float(row[name+"_im"]))


def main():
    qnms = rows("data/solver_qnm_validation.csv")
    required = {(m,n,a) for m in (2,3) for n in range(3) for a in (0,.5,.7,.9,.99,.999)}
    got = {(int(r["m"]),int(r["n"]),float(r["chi"])) for r in qnms}
    assert required <= got
    eigen_error = max(abs(c(r,"omega_Leaver")-c(r,"omega_spectral")) for r in qnms)
    assert eigen_error < 1e-10
    angular_error = 0
    for r in rows("data/angular_wolfram.csv"):
        a = float(r["chi"])
        angular_error = max(angular_error,abs(angular(int(r["m"]),a*c(r,"omega"))[0]-c(r,"A_ref")))
    assert angular_error < 1e-12
    spin = rows("data/physical_response.csv")
    raw_profiles = rows("data/frequency_scans.csv")
    assert len(raw_profiles)==23*len(spin)
    circle_error, holdout = [], []
    import io
    from intermediates import read_records
    prefix = "pair_and_models/scalar_kerr/"
    contents = read_records([prefix+r["samples_csv"] for r in spin])
    profiles = {key[len(prefix):]: value for key,value in contents.items()}
    for r in spin:
        a, m = float(r["a"]), int(r["m"])
        raw = list(csv.DictReader(io.StringIO(profiles[r["samples_csv"]].decode("utf-8-sig"))))
        circ = [p for p in raw if p["n"]=="1" and p["sample"]=="circle"]
        assert len(circ)==20
        numerical = np.mean([c(s,"q")*c(s,"z") for s in circ])
        R, delta, z, G = (c(r,k) for k in ["residue","delta","z","regular_at_physical"])
        pole = R/delta
        assert abs(c(r,"delta_z")-delta*z)<1e-12*(1+abs(delta*z))
        assert abs(float(r["pole_fraction_amplitude"])-abs(pole)/(abs(pole)+abs(G)))<1e-13
        assert abs(c(r,"minus_i_delta_z")+1j*delta*z)<1e-12
        assert np.isfinite(numerical) and np.isfinite(G)
        if m==2 and a in (0,.5,.7,.8,.9,.99,.999):
            circle_error.append(abs(numerical-R)/abs(R))
            holdout.append(abs(z-pole-G)/abs(z))
    assert max(circle_error)<4e-9 and max(holdout)<5e-8
    r5=rows("data/schwarzschild_kerr_transfer.csv")
    bench=[r for r in r5 if r["degree"]=="96" and r["observer"] in ("8","-8")]
    assert len(bench)==2 and max(float(r["relative_difference"]) for r in bench)<.006
    for r in rows("data/derivative_response.csv"):
        assert float(r["physical_z"])==0 and float(r["abs_frozen_R_num"])>0
        assert (ROOT/r["samples"]).is_file()
    deep=rows("data/deep_residue_scaling.csv")
    for m in (2,3):
        subset=[r for r in deep if int(r["m"])==m]
        end=min(subset,key=lambda r:float(r["epsilon"]))
        pair=[float(r["abs_Kpole_same_phase_exponent"]) for r in subset if r["abs_Kpole_same_phase_exponent"]]
        assert float(end["epsilon"])==1e-10 and len(pair)>=12
        assert max(abs(x) for x in pair)<1.1e-4
        assert float(end["Kpole_rel_complex_match_error"])<2e-6
    print(f"QNM roots {len(qnms)}, max absolute deviation {eigen_error:.3g}")
    print(f"Wolfram angular reference, max absolute difference {angular_error:.3g}")
    print(f"Primary spin rows {len(spin)}, line/holdout samples {len(raw_profiles)}, deep rows {len(deep)}")
    print(f"22 table, independent circle/line {max(circle_error):.3g}, physical reconstruction {max(holdout):.3g}")


if __name__ == "__main__":
    main()
