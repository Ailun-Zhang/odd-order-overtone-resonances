"""Check scri log cancellation, finite-map closure, and low-mode Bondi charges."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import sys
import csv
from pathlib import Path
sys.dont_write_bytecode=True
from compute_parts import (COMPONENTS,DATA,DRIVE,K1,KC,LaurentSphere,first,second_fields,
                           rate,emm,key_lies,project_second,write_rows,field_columns)
from endpoint import constants,regular_at_scri,log_pencil,log_fields
from frozen_source import apply_pencil,parameters
import numpy as np


def charge_parts(space):
    p={k:first(space,mirror=k==(0,1)) for k in K1}
    h1={k:x[1] for k,x in p.items()}
    xi1={k:x[2] for k,x in p.items()}
    b1={k:x[3] for k,x in p.items()}
    modes=project_second(space,second_fields(space,p))
    k=(1,1)
    from physical_bondi_checks import check_charges
    direct=key_lies(space,xi1,{j:-(h1[j]+b1[j])/2 for j in K1})[k]
    trace=0
    for j in K1:
        other=(k[0]-j[0],k[1]-j[1])
        if other in b1:
            a=b1[j][:,:,2:,2:]; b=b1[other][:,:,2:,2:]
            trace+=np.einsum("vab,nvbc,vcd,nvda->nv",space.inv_omega,a,space.inv_omega,b)
    trace/=2*space.r[:,None]**2
    w=2*np.pi*space.w
    output=[]
    for part in ("direct", "00","10","20","30","40", "full"):
        if part=="direct":
            metric=direct
        elif part=="full":
            metric=direct+sum(v[k] for v in modes.values() if k in v)
        else:
            metric=modes[part][k]
        xi,b=space.to_bondi(metric,rate(k),emm(k),trace if part in ("direct","full") else 0)
        mm=np.sum(w*space.coeff(b[:,:,0,0],1))/(8*np.pi)
        jj=-3*np.sum(w*space.coeff(b[:,:,0,3],1))/(16*np.pi)
        output.append(dict(component=part,deltaM_re=mm.real,deltaM_im=mm.imag,deltaJ_re=jj.real,deltaJ_im=jj.imag))
        if part=="full":
            _,em,_,ej,shear=check_charges(space,{"b1":b1,"b2":{k:b}})
            assert abs(mm-em)<2e-8 and abs(jj-ej)<2e-8 and shear<1e-8
    return output


def main():
    c,d,_=parameters()
    with (DATA/"einstein_scri_source.csv").open() as f:
        sr=np.array([complex(float(r["sigma_re"]),float(r["sigma_im"])) for r in csv.DictReader(f)])
    phases=np.exp(2j*np.pi*np.arange(64)/64)
    test=.016*phases
    radialend=np.polynomial.polynomial.polyval(test,sr[:11])
    out=[]
    for tag in ("","_alt","_alt2"):
        allc=[constants(name,tag) for name in COMPONENTS]
        end=sum(regular_at_scri(name,test,tag=tag) for name in COMPONENTS)
        defs=dict(max_power_c_total_vs_radial=max(abs(sum(z[f"c{j}"] for z in allc)-c[j]) for j in range(4)),
                  contact_total_vs_radial=abs(sum(z["D"] for z in allc)-d),
                  max_term_coef_change=max(abs(z[key]-constants(name)[key]) for name,z in zip(COMPONENTS,allc) for key in ("c0","c1","c2","c3","D","log_sigma")),
                  max_sector_endpoint_change_at_radius016=max(np.max(np.abs(regular_at_scri(name,test,tag=tag)-regular_at_scri(name,test))) for name in COMPONENTS),
                  sum_logs_abs=abs(sum(z["log_sigma"] for z in allc)),
                  max_sum_end_vs_radial_at_radius016=np.max(np.abs(end-radialend)))
        out.append(dict(tag=tag or "main",**defs))
    # Differentiate the full log field away from both endpoints to test the
    # analytic residual and the cancellation formula used on the last element.
    s=np.array([.14,.5,1,.55-.3j])
    h,hp,hpp,_=log_fields(s)
    direct=apply_pencil(s,h*np.log(s),hp*np.log(s)+h/s,hpp*np.log(s)+2*hp/s-h/s**2)
    assert np.max(abs(direct-log_pencil(s)))<2e-12
    assert np.max(abs(direct+4j*DRIVE/s-log_pencil(s,True)))<2e-12
    assert all(row["sum_logs_abs"]<1e-9 for row in out)
    assert all(row["max_sum_end_vs_radial_at_radius016"]<3e-7 for row in out)
    write_rows("bondi_parts_stability.csv",out)
    charges=[]
    for tag,pars in (("main",(.025,64,14,20,15)),("alt",(.029,64,15,20,13))):
        for v in charge_parts(LaurentSphere(*pars)):
            charges.append(dict(tag=tag,**v))
    write_rows("bondi_parts_charges.csv",charges)
    print(out)
    print(charges[:7])


if __name__=="__main__":
    main()
