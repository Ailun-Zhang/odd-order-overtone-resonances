"""Evaluate full second-order equations and the target cubic source on independent radial panels."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
import numpy as np
from coupled_metric import (CHANNELS, DATA, DRIVE, FIELDS, OMEGA, Coupled, LogPanel,
                            freq, frequency_phase, write_table)
from projections import master_source, quadratic_projections
from verify import bianchi


def parts(tag,z):
    return {tag+"_re":float(z.real),tag+"_im":float(z.imag)}


def run_panel(a,b,n,angle,samples):
    coupled = Coupled(a,b,n,angle)
    t = coupled.panel
    frows = []
    # Enlarge the metric interpolation interval to evaluate independent Einstein residuals.
    lo,hi = np.min(samples), np.max(samples)
    chunk=LogPanel(2+np.exp(.84*np.log(lo-2)+.16*np.log(a-2)),
                   2+np.exp(.84*np.log(hi-2)+.16*np.log(b-2)),n-4)
    for r in chunk.r:
        s,_,_=coupled.residuals_and_cubic(r)
        frows.append([s[key]/frequency_phase(DRIVE,r) for key in FIELDS])
    field = np.asarray(frows)
    dfield = np.array([chunk.dr(DRIVE,z) for z in field.T]).T
    out = []; mets = []; checks=[]
    for r in samples:
        s,errors,_=coupled.residuals_and_cubic(r)
        phase=frequency_phase(DRIVE,r)
        ds=dict(zip(FIELDS,chunk.interpolate(dfield,r)*phase))
        predicted=chunk.interpolate(field,r)*phase
        correct=np.array([s[key] for key in FIELDS])
        interp_error=np.linalg.norm(predicted-correct)/np.linalg.norm(correct)
        absbi, relbi = bianchi(r,2,DRIVE,s,ds)
        se,_=master_source(r,2,DRIVE,s,ds)
        # MP equation uses Box_2-V. The compact solver RHS multiplies it by 4/sigma².
        compact=4*se/(2/r)**2/phase
        row=dict(r=r,n_radial=n,n_angular=angle)
        row.update(parts("raw_tortoise",se*(1-2/r)))
        row.update(parts("raw_compact",compact))
        for key in FIELDS:
            if not key.startswith("P"):
                row.update(parts(key,s[key]))
        out.append(row)
        original=quadratic_projections(r,angle,48)
        for lm in CHANNELS:
            l,m=lm
            active=(("Qtt","Qtr","Qrr","Qb") if l==0 else
                    ("Pt","Pr") if l==1 else ("Pt","Pr","P") if l%2 else
                    ("Qtt","Qtr","Qrr","Qt","Qr","Qb","Qsharp"))
            qscale=max(abs(original[lm][key]) for key in active)
            local=max(abs(errors[lm][key]) for key in active)
            checks.append(dict(r=r,n_radial=n,n_angular=angle,l=l,m=m,
                            max_einstein_residual=local,relative_to_channel_max=local/qscale,
                            cubic_bianchi_relative=relbi,cubic_Q_interpolation_relative=interp_error))
            vals=coupled.radial(l,m,r)[:,0]/frequency_phase(freq(m),r)
            zeros=(0j,)*4
            h = dict(zip(("htt","htr","hrr","r2K","odd_ht","odd_hr"),((*zeros,*vals)
                         if l%2 else (*vals,0j,0j))))
            met=dict(r=r,l=l,m=m,n_radial=n,n_angular=angle)
            for key,z in h.items():
                met.update(parts(key,z))
            mets.append(met)
    return out,mets,checks


def main():
    sources=[]; metrics=[]; checks=[]
    for n,angle in [(22,10),(28,14)]:
        for a,b,lo,hi in [(2.115,3.3,2.2,3.),(2.65,7.2,3.18,6.25),(5.5,22.,7.,18.)]:
            samples=2+np.geomspace(lo-2,hi-2,12)
            for container, block in zip((sources,metrics,checks),run_panel(a,b,n,angle,samples)):
                container.extend(block)
    write_table("cubic_source_interior.csv",sources)
    write_table("second_order_metric_interior.csv",metrics)
    write_table("coupled_equation_checks.csv",checks)
    n=len(sources)//2
    delta=[]
    for a,b in zip(sources[:n],sources[n:]):
        get=lambda row:complex(row["raw_compact_re"],row["raw_compact_im"])
        delta.append(abs(get(a)-get(b))/max(abs(get(b)),1e-20))
    print("max two-resolution change",max(delta))
    for tag in ("relative_to_channel_max","cubic_bianchi_relative","cubic_Q_interpolation_relative"):
        worst=max((r for r in checks if r["n_radial"]==28),key=lambda r:r[tag])
        print(tag,worst[tag],"at r",worst["r"],"l,m",worst["l"],worst["m"])


if __name__ == "__main__":
    main()
