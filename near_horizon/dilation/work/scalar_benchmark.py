'Scalar benchmark.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
PF = HERE.parents[1]
rows = list(csv.DictReader(open((_RELEASE_ROOT / 'pair_and_models/scalar_kerr') / "data" / "physical_response.csv")))
out = ["chi eps | R_1 | R_1/eps | -i Delta z (pair drive) | (-i Delta z)/eps | 'EPSK_s'=2(1+eps)|Delta z| | K_tau_s(pair)=EPSK_s/eps"]
for r in rows:
    if r["m"] != "2" or r["n"] != "1":
        continue
    a = float(r["a"]); eps = float(r["epsilon"])
    if eps < 1e-3:
        continue
    R = complex(float(r["residue_re"]), float(r["residue_im"]))
    try:
        mdz = complex(float(r["minus_i_delta_z_re"]), float(r["minus_i_delta_z_im"]))
    except ValueError:
        mdz = complex("nan")
    epsk = 2 * (1 + eps) * abs(mdz)
    out.append("%.7f %.5f | %+.6f%+.6fi | %+.5f%+.5fi | %+.6f%+.6fi | %+.5f%+.5fi | %.5f | %.5f" % (
        a, eps, R.real, R.imag, (R / eps).real, (R / eps).imag, mdz.real, mdz.imag, (mdz / eps).real, (mdz / eps).imag,
        epsk, epsk / eps))
out.append("asymptotic smooth law (projection): R_1/eps -> -0.171281 (inner) ; K_tau_s -> -2i(-0.171281) = +0.342562 i")
txt = "\n".join(out)
print(txt)
(HERE / "scalar_benchmark.out").write_text(txt + "\n", encoding="utf-8")
