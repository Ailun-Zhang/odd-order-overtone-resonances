"""Recalculate quoted diagnostics from result tables and check the local references."""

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
import io
import re
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
PROJECTION_DIR=(_RELEASE_ROOT / 'near_horizon/projection')/"work"


def rows(name,root=HERE):
    with (root/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def main():
    for script in HERE.glob("*.py"):
        ast.parse(script.read_text(encoding="utf-8"))
    print("SCALAR: eps, relative errors at the two cuts, interface spread, degree spread")
    scalar=rows("scalar_completion.csv")
    es=sorted({float(r["eps"]) for r in scalar},reverse=True)
    for e in es:
        group=[r for r in scalar if float(r["eps"])==e]
        a,b=group[2:]
        spread=abs(complex(a["predicted"])-complex(b["predicted"]))
        grid=abs(complex(a["direct"])-complex(group[0]["direct"]))
        print(e,*(float(r["rel_error"]) for r in (a,b)),spread,grid)
        assert grid<6e-12
    assert len(es)==6 and max(float(r["rel_error"]) for r in scalar[-2:])<.00104
    ibp=max(float(r["outer_ibp_diff"]) for r in scalar)
    law=rows("scalar_law.csv")
    assert ibp<1e-13 and float(law[-1]["rel_diff"])<.000226
    print("max scalar exterior formulation difference",ibp,"smallest-e analytic law error",law[-1]["rel_diff"])
    print("period difference",max(float(r["period_repeat"]) for r in law))
    sky,shr=rows("bondi_sky.csv"),rows("bondi_shear.csv")
    angular=max(float(r["operator_error"]) for r in sky)
    shear=max(float(r["harmonic_kernel_difference"]) for r in shr)
    assert angular<4e-14 and shear<1e-13
    print("Bondi max matrix vs quadrature; cutoff; retarded kernel vs harmonics",angular,
          max(float(r["cutoff_change"]) for r in sky),shear)
    print("Bondi low multipoles",[(r["L"],r["P_L_average"],r["epsilon_aspect_moment"]) for r in sky[:5]])
    ax=[r for r in rows("axial_annuli.csv") if r["nodes"]=="10"]
    axj=max(float(r["error"]) for r in ax)
    axt=max(float(r["Qt_error"]) for r in ax)
    ext=rows("axial_exterior.csv")
    print("axial vs radial charge differences; J degree and ODE start error",axj,axt,max(float(r["grid_error"]) for r in ext))
    assert axj<7e-11 and axt<3e-8
    for r in ext:
        if r["branch"]=="smooth" and float(r["r"]) in (1.2,2.,4.):
            print("smooth finite Kerr",r["eps"],r["r"],r["J_from_S"],r["M_from_S"],r["two_M_minus_J_over_eps"])
    throat=rows("axial_throat.csv")
    u=np.array([1/(1+float(r["x"])) for r in throat])
    jl=np.array([float(r["from_source"]) for r in throat])
    c=np.polynomial.polynomial.polyfit(u,jl,1)
    print("throat J intercept and 1/(1+x) coefficient, residual",c,max(abs(jl-c[0]-u*c[1])))
    assert max(abs(jl-c[0]-u*c[1]))<1e-9
    relax=[r for r in rows("relaxing_kerr.csv") if r["prescription"]=="u" and float(r["r"])==2]
    print("relaxing Kerr difference/epsilon", [float(r["ratio_error_over_eps"]) for r in relax])
    g=rows("gravity_overlap.csv")
    def extrapolate(k,offset=0):
        y=[complex(r[k]) for r in g]
        return (4*y[-1-offset]-y[-2-offset])/3
    cols="range_C current_C scale_tangent_C sum_C vacuum_slope_C slope_current_C".split()
    v=np.array([extrapolate(k) for k in cols])
    err=np.abs(v-[extrapolate(k,1) for k in cols])
    print("large radius intercepts",dict(zip(cols,v)),"fit changes",err)
    assert max(err)<4e-8 and abs(v[0]-v[1])<1e-8 and abs(v[3])<1e-8
    assert abs(v[0]+c[0]*v[4])<3e-8 and abs(v[4]-v[5])<1e-8
    print("C + Jmouth C_slope",v[0]+c[0]*v[4])
    charge=rows("charge_projection.csv")
    grerr=max(float(r["abs_reconstruction_error"]) for r in charge if r["gauss"]=="14")
    allproj={}
    for e in sorted({float(r["eps"]) for r in charge},reverse=True):
        for degree in ("12","18"):
            rr=[r for r in charge if float(r["eps"])==e and r["charge_degree"]==degree and r["gauss"]=="14"]
            allproj[e,degree]=sum(complex(r["projected_bulk"]) for r in rr)
        p=allproj[e,"18"]
        print("charge projection sum",e,p,abs(p)/e,"fit change",abs(p-allproj[e,"12"]))
    print("conformal reconstruction max absolute",grerr)
    assert grerr<5e-12
    gauge=rows("gauge_interface.csv")
    err=max(float(r["relative_error"]) for r in gauge if r["order"]=="14")
    print("compact gauge face max relative",err)
    assert err<2e-12
    sub=rows("range_subtraction.csv")
    err=max(float(r["abs_relative"]) for r in sub if r["gauss"]=="20")
    print("cutoff range vs EH flux max relative",err)
    assert err<3e-11
    old=rows("gravity_fp_42.csv",PROJECTION_DIR)[-1]
    keys=["direct","m4","neutral_rest","explicit_scale"]
    partial=sum(complex(old[k]) for k in keys)
    assert abs(partial-complex(old["sum"]))<1e-13
    old38=rows("gravity_fp_38.csv",PROJECTION_DIR)[-1]
    print("projection finite parts (readback)",[(k,old[k]) for k in keys],"sum",partial,
          "resolution change",max(abs(complex(old[k])-complex(old38[k])) for k in keys+["sum"]))
    print("frozen threshold check",1/np.sqrt(2*abs(-.00135358+.00555220j)))
    report=HERE.parent/"README.md"
    if report.exists():
        refs=re.findall(r"^\[[^\]]+\]: (.+)$",report.read_text(encoding="utf-8"),re.M)
        for ref in refs:
            if not ref.startswith("https:"):
                target=(report.parent/ref.strip("<>")).resolve()
                if target!=HERE/"verification.txt":
                    assert target.is_file(),ref
        print("checked report reference targets",len(refs))
    print("All numerical checks passed.")


if __name__=="__main__":
    log=io.StringIO()
    with redirect_stdout(log):
        main()
    print(log.getvalue(),end="")
    record=HERE/"verification.txt"
    record.write_text(log.getvalue(),encoding="utf-8")
    assert record.read_text(encoding="utf-8")==log.getvalue()
