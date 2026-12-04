"""Rebuild the full mixed Einstein source and Bondi map for a changed neutral input.

Used as an independent check on adding separately propagated homogeneous
responses. The channel substitutions live only in this process.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv

from stokes_response import counter, half_jump, outgoing_neutral
import numpy as np
from numpy.polynomial import polynomial as poly
import bondi
from coupled_metric import DATA, DRIVE
from bondi import LaurentSphere
from multidomain import MultiDomain
from phase_source import coefficients, ring
from radial_fields import channel
from verify_bondi import endpoint
from frozen_source import apply_pencil


def solve(choice, angle=56., degree=18):
    with (DATA/"stokes_calibration.csv").open(newline="") as f:
        probes = list(csv.DictReader(f))

    def value(r, key):
        return complex(float(r[key+"_re"]), float(r[key+"_im"]))
    scales = {}
    for r in probes:
        ell = int(r["L"])
        if choice == "catalog":
            scales[ell] = value(r, "catalog_minus_median_H2") / value(r, "H2_upper_minus_median")
        else:
            scales[ell] = 1 if choice == "upper" else -1
    ds = {ell:channel(ell, 0) for ell in scales}
    initial = {ell:d["average"] for ell,d in ds.items()}
    scri_metric = bondi.scri_quadratic_solution

    def changed_outer(s, ell, m, *args):
        v = scri_metric(s, ell, m, *args)
        return v + scales[ell]*outgoing_neutral(s, ell) if m==0 else v
    try:
        for ell in ds:
            # 'average' here is scaled for unit parent master. The public
            # half_jump interface uses two parents normalized by sqrt(6).
            ds[ell]["average"] = initial[ell] + 6*scales[ell]*half_jump(ell)[0]
        bondi.scri_quadratic_solution = changed_outer
        s = LaurentSphere(.023, 64, 15, 20, 16)
        z = bondi.cubic_asymptotics(s, check_sources=True)
        shift = z["shift"]*s.f**(-4*bondi.rate(bondi.KC))
        c = {j:s.coeff(shift, -j) for j in range(4)}
        src = endpoint(s, z, {-j:cc for j,cc in c.items()})
        expansion = [s.coeff(src,j)/2**j for j in range(11)]
        horizon_circle = ring(0., .23, 80)
        hs = coefficients(horizon_circle, 10)[0]
        pole = np.fft.fft(hs)[-2]*.23**2/len(hs)
        k = pole/(1+4j*DRIVE)
        def horizon_term(sig):
            y = 1-sig
            return apply_pencil(sig,-k*sig/y,-k/y**2,-2*k/y**3)
        sig = 1-horizon_circle.y
        regular = hs+counter(sig,c)+horizon_term(sig)
        hco = np.fft.fft(regular)[:20]/(len(hs)*.23**np.arange(20))
        def sample(sig):
            y = 1-sig
            if abs(y)<.14:
                return poly.polyval(y,hco)
            if abs(sig)<.020:
                return poly.polyval(sig,expansion)+horizon_term(sig)
            radius = .29*min(abs(y),abs(sig),1-abs(y))
            grid = ring(y, radius, 27)
            return np.mean(coefficients(grid, 10)[0]+counter(1-grid.y,c)+horizon_term(1-grid.y))
        g = MultiDomain(angle=angle, degree=degree, boundaries=(0,.025,.06,.15,.35,.65,.86,1))
        full = {sig:sample(sig) for sig in np.unique(g.sigma)}
        rhs = g.source_rhs(np.array([full[sig] for sig in g.sigma]))
        amplitude = np.sqrt(6)*(g.outgoing(DRIVE,rhs)+z["contact"])
        measured_shears = {ell:z["quadratic_shears"][ell,0] for ell in ds}
    finally:
        bondi.scri_quadratic_solution = scri_metric
        for ell,d in ds.items():
            d["average"] = initial[ell]

    with (DATA/"neutral_conventions.csv").open(newline="") as f:
        tag = {"upper":"upper_r_only", "lower":"lower_r_only", "catalog":"catalog_matched"}[choice]
        row = next(r for r in csv.DictReader(f) if r["case"]==tag)
    prediction = value(row, "z_or_partial")
    with (DATA/"resolvent_quadratic_contour_endpoints.csv").open(newline="") as f:
        med = {int(r["ell"]):value(r,"median_TT_strain_ratio") for r in csv.DictReader(f)
               if int(r["m"])==0}
    max_herr = max(abs(measured_shears[int(r["L"])]-med[int(r["L"])]-
                       scales[int(r["L"])]*value(r,"H2_upper_minus_median")) for r in probes)
    print(choice,amplitude,"error relative to additive propagation",abs(amplitude-prediction),
          "quadratic metric-to-shear max error",max_herr,flush=True)
    assert abs(amplitude-prediction)<5e-7 and max_herr<2e-8
    return dict(choice=choice, angle=angle, degree=degree, full_re=amplitude.real, full_im=amplitude.imag,
                from_linear_probe_re=prediction.real, from_linear_probe_im=prediction.imag,
                abs_difference=abs(amplitude-prediction), max_quadratic_shear_error=max_herr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("choice", choices=("upper","lower","catalog"))
    args = parser.parse_args()
    row = solve(args.choice)
    with (DATA/f"stokes_full_{args.choice}.csv").open("w",newline="") as f:
        out = csv.DictWriter(f,row)
        out.writeheader()
        out.writerow(row)
