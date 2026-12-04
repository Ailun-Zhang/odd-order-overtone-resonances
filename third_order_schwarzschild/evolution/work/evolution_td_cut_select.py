"""Select blind, real-waveform neutral endpoints by joint fit accuracy.

Only the real retarded impulse fit table and zero-data (4,4) endpoint
summary are read. Rows identified by N are alternatives, not a convergence
sequence. The positive-frequency parent master has value 1 at scri.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from collections import defaultdict

import numpy as np

from evolution_td_cut import DATA, write


def read(name):
    with (DATA/name).open() as f:
        return list(csv.DictReader(f))


def main():
    fits=defaultdict(list)
    for r in read("linear_td_cut_pv_fits.csv"):
        row={k:float(v) for k,v in r.items()}
        key=tuple(int(row[k]) for k in ("ell","N","t_start","scale","power","terms","qnm_pairs"))
        fits[key].append(row)
    def score(key):
        return max(max(i["train_max_err_over_peak"],i["test_max_err_over_peak"]) for i in fits[key])
    direct = {r["endpoint"]:complex(float(r["master_re"]),float(r["master_im"]))
              for r in read("quad_td_direct44_endpoint_summary.csv")}
    selections = dict(primary=[],alt1=[],alt2=[])
    profiles=[]
    for ell in (2,3,4):
        ordered=sorted([k for k in fits if k[0]==ell],key=score)
        main=next(k for k in ordered if k[1]==96)
        # Alternative 1 changes resolution and the split time. Alternative 2
        # includes the leading Price power suggested by the measured late tail;
        # its scale differs if the primary already makes this restriction.
        alt1=next(k for k in ordered if k[1]==64 and k[2]!=main[2])
        alt2=next(k for k in ordered if k[1]==96 and k[4]==ell+1 and k!=main
                  and (main[4]!=ell+1 or k[3]!=main[3]))
        for label,key in zip(("primary","alt1","alt2"),(main,alt1,alt2)):
            records=sorted(fits[key],key=lambda r:r["sigma"])
            l,n,split,scale,p,terms,pairs=key
            hint=dict(t_split=split,tail_scale=scale,leading_power=p,tail_terms=terms,
                      qnm_pairs=pairs,score=score(key))
            row=dict(ell=l,m=0,N=n,master_horizon_re=records[-1]["PV_re"],
                     master_horizon_im=records[-1]["PV_im"],master_scri_re=records[0]["PV_re"],
                     master_scri_im=records[0]["PV_im"],fit="causal_impulse_continuum",
                     input_orders=str(n),**hint)
            selections[label].append(row)
            profiles.extend(dict(label=label, **r) for r in records)
    for label,rows in selections.items():
        n=rows[0]["N"]
        rows.insert(0,dict(ell=4,m=4,N=n,master_horizon_re=direct["horizon"].real,
                           master_horizon_im=direct["horizon"].imag,master_scri_re=direct["scri"].real,
                           master_scri_im=direct["scri"].imag,fit="direct44_window_median",
                           input_orders="64,80",t_split="",tail_scale="",leading_power="",
                           tail_terms="",qnm_pairs="",score=""))
        write(f"linear_td_cut_endpoints_{label}.csv",rows)
        print(label,[(r["ell"],r["m"],r["master_scri_re"],r["master_horizon_re"]) for r in rows])
    write("linear_td_cut_selected_profiles.csv",profiles)


if __name__=="__main__":
    main()
