"""Offline consistency checks on the reported Kerr spectra, rankings and fits."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import math
import re
from collections import defaultdict
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
from scipy.special import roots_laguerre

ROOT = Path(__file__).resolve().parents[1]
getcontext().prec = 50


def rows(name):
    with (ROOT / "data" / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def z(row, prefix):
    return complex(float(row[prefix+"re"]), float(row[prefix+"im"]))


def same(a, b, rel=1e-11, absolute=1e-13):
    if not math.isclose(a,b,rel_tol=rel,abs_tol=absolute):
        raise AssertionError((a,b))


def check_catalog(report):
    frequencies = {(float(r["chi"]),int(r["ell"]),int(r["m"]),int(r["n"])): z(r,"")
                   for r in rows("selection_poles")}
    groups = defaultdict(list)
    for r in rows("selection_products"):
        spin,m,k = float(r["chi"]),int(r["m"]),int(r["order"])
        q=k//2
        u,c = int(r["unconjugated_n1"]),int(r["conjugated_n1"])
        w0,w1 = [frequencies[spin,m,m,n] for n in (0,1)]
        source = (q+1-u)*w0+u*w1-(q-c)*w0.conjugate()-c*w1.conjugate()
        target = frequencies[spin,m,m,int(r["target_n"])]
        assert abs(z(r,"source_")-source) < 5e-15
        assert abs(z(r,"target_")-target) < 5e-15
        same(abs(source-target)/(-target.imag), float(r["d"]))
        groups[spin,m,k].append(r)
    assert len(groups)==20 and sum(map(len,groups.values()))==1440
    for (_,_,k), group in groups.items():
        assert len(group)==(48 if k==3 else 96)
        assert [int(r["rank_in_search"]) for r in group]==list(range(1,len(group)+1))
        assert [float(r["d"]) for r in group]==sorted(float(r["d"]) for r in group)
    section=report.partition("### Closest cubic")[2].partition("## 4.")[0]
    tab=[line.strip("|").split("|") for line in section.splitlines() if re.match(r"^\| 0(?:\.\d+)? \|",line)]
    assert len(tab)==5
    for spin,*vals in tab:
        for val,(m,k) in zip(vals,[(2,3),(2,5),(3,3),(3,5)]):
            same(float(val.replace("*","")),float(groups[float(spin),m,k][0]["d"]),rel=1e-5)
    for r in rows("detuning_vs_spin")+rows("selection_cross_ell"):
        diff=z(r,"source_")-z(r,"target_")
        assert abs(z(r,"delta_")-diff) < 4e-15
        same(abs(diff)/(-float(r["target_im"])),float(r["d"]))
    for r in rows("selection_supplementary_finite"):
        same(abs(2*z(r,"parent_")-z(r,"target_"))/(-float(r["target_im"])),float(r["d"]))
    print("Catalog: 1440 independently reconstructed comparisons and 20 printed minima")


def check_spectra():
    mst={Decimal(1)-Decimal(r["one_minus_chi"]):r for r in rows("zdm_mst")}
    maximum=Decimal(0)
    for r in rows("zdm_leaver"):
        spin=Decimal(r["chi"])
        for n in (0,1):
            errs=[Decimal(r[f"w{n}_{c}"])-Decimal(mst[spin][f"w{n}_{c}"]) for c in ("re","im")]
            maximum=max(maximum,sum(v*v for v in errs).sqrt())
        dx=Decimal(r["w0_re"])-Decimal(r["w1_re"])
        dy=3*Decimal(r["w0_im"])-Decimal(r["w1_im"])
        expected=(dx*dx+dy*dy).sqrt()/(-Decimal(r["w1_im"]))
        assert abs(expected-Decimal(r["relative"])) < Decimal("4e-24")
    assert maximum < Decimal("1.14e-22")
    for r in rows("eikonal_comparison"):
        ell=int(r["ell"])
        diff=z(r,"omega0_")*2-z(r,"omega0_").conjugate()-z(r,"omega1_")
        assert abs(diff-z(r,"delta_"))<8e-15
        same(-2*float(r["b"])/(ell+.5),float(r["wkb_delta_re"]))
        same(-3*float(r["c"])/(ell+.5)**2,float(r["wkb_delta_im"]))
    print("Eight Leaver/MST spins, maximum complex pole difference",f"{maximum:.3E}")


def check_waveforms():
    x, weights=roots_laguerre(48)
    rootw=np.sqrt(weights)
    for r in rows("response_spin"):
        mode=z(r,"omega221_")
        w0=z(r,"omega220_")
        tone=2*w0-w0.conjugate()
        gamma=-mode.imag
        delta=1j*(tone-mode)
        t=x/(2*gamma)
        for key,y in [("tone",np.exp(-delta*t)),("switched",-np.expm1(-delta*t)/delta)]:
            # Gauss-Laguerre applies after dividing by the target exponential.
            for columns,tag in [(np.ones((len(t),1)),"amp"),(np.column_stack((np.ones(len(t)),t)),"amp_freq_tangent")]:
                design=rootw[:,None]*columns
                measured=rootw*y
                co=np.linalg.lstsq(design,measured,rcond=None)[0]
                residual=np.linalg.norm(measured-design@co)/np.linalg.norm(measured)
                same(residual,float(r[f"{key}_{tag}_resid_norm_frac"]),absolute=5e-15)
    thresholds={(r["detector"],r["fit"],r["omission"]):r for r in rows("response_detector_thresholds")
                if float(r["taper_width_M"])==1}
    series=rows("response_bias_snr")
    assert len(thresholds)==60 and len(series)==960
    for row in series:
        r=thresholds[row["detector"],row["fit"],row["omission"]]
        rho=float(row["rho_RD"])
        same(float(row["abs_deltaB_over_sigmaB"]),rho/float(r["rhoRD_at_one_sigma_B"]))
        same(float(row["sigmaB_over_absB"])*rho,float(r["sigmaB_over_absB_times_rhoRD"]))
        same(float(row["residual_SNR"]),rho/float(r["rhoRD_at_unit_residual"]))
    print("29 spin projections checked by independent quadrature; 960 SNR rows verified")


def check_links(report):
    for source in [ROOT/"README.md",*(ROOT/"work").glob("*/README.md")]:
        txt=source.read_text(encoding="utf-8-sig")
        assert txt.count(r"\[")==txt.count(r"\]") and txt.count(r"\(")==txt.count(r"\)")
        prose=re.sub(r"\\\[.*?\\\]|\\\(.*?\\\)","",txt,flags=re.S)
        for dest in re.findall(r"\]\(([^)\s]+)\)",prose):
            if "://" not in dest and not dest.startswith("#"):
                assert (source.parent / dest.split("#")[0]).exists(),(source,dest)
    expected=0
    for line in report.splitlines():
        if line.startswith("|"):
            cols=line.count("|")
            if expected:
                assert expected==cols,line
            expected=cols
        else:
            expected=0
    for path in (ROOT / "data").glob("*.csv"):
        with path.open(encoding="utf-8-sig",newline="") as source:
            table=csv.reader(source)
            width=len(next(table))
            assert all(len(row)==width and all(cell.strip() for cell in row) for row in table),path
    print("Report links, equation delimiters, Markdown table widths and CSV field counts verified")


if __name__=="__main__":
    report=(ROOT/"README.md").read_text(encoding="utf-8-sig")
    check_catalog(report)
    check_spectra()
    check_waveforms()
    check_links(report)

