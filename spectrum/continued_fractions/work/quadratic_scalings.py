"""Power fits and complex expansion coefficients for every grid-winning quadratic."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
import pandas as pd
import argparse

from analyze_named import DATA, power_fit


def main(full_branch_window=False):
    dest = DATA/"atlas_full_branch_window" if full_branch_window else DATA
    trackpath=dest/"quadratic_tracks.csv" if full_branch_window else DATA/"atlas_quadratic_tracks.csv"
    tracks = pd.read_csv(trackpath,float_precision="round_trip")
    catalog = pd.read_csv(DATA/"atlas_products.csv.gz").set_index("product_id")
    modes = pd.read_csv(DATA/"atlas_modes.csv").set_index("id")
    angular = pd.read_csv(DATA/"extremal_angular.csv").set_index(["l","m"])
    cross = pd.read_csv(DATA/"branch_crossids.csv").dropna(subset=["canonical_n"])
    near = {(r.l,r.m,int(r.canonical_n)):r.k for r in cross.itertuples()}

    def pole(mode_id):
        mode = modes.loc[abs(mode_id)]
        l, m, n = int(mode.l),int(mode.m),int(mode.n)
        k = n if mode.family=="ZDM" else near.get((l,m,n))
        if k is None:
            return None
        row = angular.loc[(l,m)]
        d = complex(row.delta_re,row.delta_im)
        v = -(d+1j*(k+.5))/2
        return v if mode_id>0 else -v.conjugate()

    rows = []
    for (pid,tid),g in tracks.groupby(["product_id","target_id"]):
        cat = catalog.loc[pid]
        a,b,t = pole(cat.a),pole(cat.b),pole(tid)
        is_zdm = all(z is not None for z in (a,b,t))
        c1_th = (a+(b if cat.form_code==0 else -b.conjugate())-t) if is_zdm else complex(np.nan,np.nan)
        for cap in (.016,.035,.06):
            tail = g[(g.eps<=cap)&g.q.notna()]
            eps = tail.eps.to_numpy()
            dif = (tail.delta_re+1j*tail.delta_im).to_numpy()
            p,amp,phased,scatter = power_fit(eps,dif)
            coeff = np.polynomial.polynomial.polyfit(eps,dif/eps if is_zdm else dif,2)
            d0,d1,d2=(0j,coeff[0],coeff[1]) if is_zdm else coeff
            rows.append((pid,tid,g.iloc[0]["product"],g.iloc[0]["target"],is_zdm,cap,len(eps),
                         p,amp,phased.real,phased.imag,scatter,d0.real,d0.imag,d1.real,d1.imag,
                         d2.real,d2.imag,c1_th.real,c1_th.imag))
    cols = ("product_id target_id product target all_ZDM eps_max N p abs_C_log Re_C_mean "
            "Im_C_mean relative_complex_scatter Re_D0 Im_D0 Re_C1 Im_C1 Re_C2 Im_C2 "
            "analytic_Re_C1 analytic_Im_C1").split()
    pd.DataFrame(rows,columns=cols).to_csv(dest/"quadratic_scalings.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-branch-window",action="store_true")
    main(parser.parse_args().full_branch_window)
