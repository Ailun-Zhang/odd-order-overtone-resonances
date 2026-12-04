"""Check the throat projection against the stored scalar, gravitational and Bondi results."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import ast
import csv
from pathlib import Path
import re
import numpy as np

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE/name).open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def run():
    for f in HERE.glob("*.py"):
        ast.parse(f.read_text(encoding="utf-8"))
    for name in ("scalar_match.csv","scalar_wave.csv"):
        table = rows(name)
        for j in (0,1):
            fine = [r for r in table if int(r["degree"])==26][j::2]
            err = np.array([float(r["error_over_eps"]) for r in fine])
            assert len(err)==6 and max(err[1:]/err[:-1]) < .8 and err[-1]<.0051
            print(name,"cut",j,"errors divided by eps",err)
    p = rows("gravity_particular.csv")[-2:]
    assert max(float(r[k]) for r in p for k in ("heldout0","heldout3","heldout4"))<4e-10
    assert max(float(r["heldout"]) for r in rows("gravity_tangent_42.csv")) < 3.1e-11
    def last(n):
        return rows(f"gravity_fp_{n}.csv")[-1]
    def value(r,k):
        return complex(r[k])
    keys = ["direct","m4","neutral","explicit_scale","neutral_rest","sum"]
    a,b = last(38),last(42)
    coarse = [r for r in rows("gravity_fp_42.csv") if r["samples"]=="18"][-1]
    grain = max(abs(value(b,k)-value(coarse,k)) for k in keys)
    refit = max(abs(value(b,k)-value(a,k)) for k in keys)
    print("finite part sampling / binary resolution differences",grain,refit)
    assert grain<1.1e-7 and refit<5e-8
    assert abs(sum(complex(b[k]) for k in keys[:3])-complex(b["sum"]))<1e-14
    assert abs(complex(b["range"])) < 2e-8
    table = rows("gravity_range.csv")
    ends = []
    for k in ("scaled_density","scaled_surface"):
        vals = np.array([complex(r[k]) for r in table[-3:]])
        limits = (4*vals[1:]-vals[:-1])/3
        print("mouth",k,"limits",limits,"last point to limit",abs(limits[-1]-vals[-1]))
        ends.append(limits[-1])
        assert abs(limits[-1]-limits[-2])<1.e-8
    assert abs(ends[1]-ends[0]) < 1e-8
    assert max(float(r["absolute_error"]) for r in rows("slope.csv") if r["radial_nodes"]=="12") < 1e-13
    for x in ("2.0","7.0"):
        d = [r for r in rows("gravity_exact_direct.csv") if r["x"]==x]
        fine = 2*complex(d[-1]["exact_difference"])-complex(d[-2]["exact_difference"])
        print("direct extrapolation",x,fine,"error",abs(fine-complex(d[-1]["density1"])))
    for r in rows("bondi.csv"):
        assert float(r["quadrature_diff"])<1e-12 and abs(float(r["angular_norm"])-1)<1e-12
    root = HERE.parent
    if (root/"README.md").is_file():
        report = (root/"README.md").read_text(encoding="utf-8")
        for target in re.findall(r"^\[\w+\]: (.+)$",report,re.M):
            if not target.startswith("https://"):
                assert (root/target.strip("<>")).is_file(),target
    assert (root/"work/gravity_range.csv").is_file() and (root/"work/slope.csv").is_file()
    print("checks passed")


if __name__ == "__main__":
    run()
