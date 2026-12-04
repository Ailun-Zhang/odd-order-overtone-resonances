'Neutral transverse-cut check of the dynamical cross operator, per degree.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import numpy as np
from threadpoolctl import threadpool_limits

from causal_cascade_run import exchange,solve_forcing,verify_control
from evolution_td import RWZGrid,W220
from quadratic_td_prepare import prepare
from quadratic_td_shoot import cc,write_csv
from quadratic_td_sources import DATA,driving_frequency
from ringdown_fit import temporal_filter,fit


def outcomes(N=80,cut=.012,degree=6):
    with (DATA/"quad_td_projected_endpoints.csv").open(newline="") as f:
        endpoints=[r for r in csv.DictReader(f) if int(r["N"])==96 and int(r["m"])==0
                   and float(r["r_abs_angle_deg"])==93 and float(r["duration_M"])==.01]
    results=[]; fitdata=[]
    t=np.arange(801)*.1
    target=RWZGrid(N,2)
    w=W220+driving_frequency(0)
    for e in endpoints:
        l=int(e["ell"])
        g=RWZGrid(N,l,"odd" if l%2 else "even")
        normed=lambda pref:np.array([complex(float(e[pref+j+"_re"]),float(e[pref+j+"_im"]))
                                     for j in ("scri","horizon")])
        delta=normed("upper_r_master_")-normed("master_")
        s=-1j*driving_frequency(0)
        u,mismatch,_,_=prepare(g,s,delta,t,np.zeros((len(t),N+1),complex))
        R,h,U=exchange(g,l,0,u,t,cut,degree,(driving_frequency(0),u))
        response=np.sqrt(6)*solve_forcing(target,t,R)+h
        amps=[]
        for deg in (4,8,12):
            tf,hf=temporal_filter(t,response,w,deg,2)
            for start in (8,10,12,14,16):
                for length in (20,28,36):
                    for n in (4,5):
                        z=fit(tf,hf,w,2,start,length,n)["C"]
                        amps.append(z)
                        fitdata.append(dict(N=N,cut=cut,degree=degree,l=l,start=start,end=start+length,
                                            filter_degree=deg,qnm_pairs=n,**cc("delta_z",z)))
        amps=np.array(amps)
        center=np.median(amps.real)+1j*np.median(amps.imag)
        results.append(dict(N=N,l=l,cut=cut,degree=degree,max_hom_wave_error=np.max(
                     abs(U-np.exp(s*t[:,None])*u)),horizon_scri_matching_residual=mismatch,
                     **cc("delta_z",center),max_fit_excursion=max(abs(amps-center))))
    return results,fitdata


def main():
    rows=[]; fits=[]; controls=[]
    for n in (64,80):
        for c,k in ((.012,6),(.018,8)):
            r,f=outcomes(n,c,k)
            rows.extend(r);fits.extend(f)
            controls.append(verify_control(n,.1,c,k))
    # External reference values first enter here, after all TD measurements.
    with (DATA/"causal_cascade_old_calibration.csv").open(newline="") as f:
        ref={int(r["L"]):complex(float(r["z_upper_minus_median_re"]),
                                  float(r["z_upper_minus_median_im"])) for r in csv.DictReader(f)}
    for r in rows:
        v=ref[r['l']]
        r.update(cc("bondi_dz",v),abs_difference=abs(complex(r["delta_z_re"],r["delta_z_im"])-v))
        print(r,flush=True)
    write_csv(DATA/"causal_cascade_cutcheck.csv",rows)
    write_csv(DATA/"causal_cascade_cutcheck_fits.csv",fits)
    write_csv(DATA/"causal_cascade_440_selected.csv",controls)


if __name__=="__main__":
    with threadpool_limits(limits=1,user_api="blas"):
        main()
