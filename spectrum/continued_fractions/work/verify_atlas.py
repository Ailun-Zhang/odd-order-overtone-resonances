"""Independently read back the compressed atlas and check the nearest poles."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import argparse
import math
from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement, product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sympy.physics.wigner import clebsch_gordan


DATA = Path(__file__).resolve().parents[1]/"data"
FORMS = ("++", "+-", "+++", "++-", "+--")


def multiplicities(count, degree):
    result = Counter()
    for choice in combinations_with_replacement(sorted(count), degree):
        ways = math.prod(math.comb(count[m]+k-1,k) for m,k in Counter(choice).items())
        result[sum(choice)] += ways
    return result


def predicted_counts(ms):
    count = Counter(ms)
    groups = [multiplicities(count,n) for n in range(4)]
    return [sum(x*y for a,x in groups[form.count("+")].items()
                for b,y in groups[form.count("-")].items() if a-b in (0,2,4)) for form in FORMS]


@lru_cache(None)
def magnetic(j,m,k,n,L):
    return clebsch_gordan(int(j),int(k),int(L),int(m),int(n),int(m+n)) != 0


def check_masks(cat, ell, az):
    for i in np.random.default_rng(20261202).choice(len(cat),200,replace=False):
        row = cat.iloc[i]
        form = FORMS[int(row.form_code)]
        ids = [row.a,row.b,row.c]
        ma, mb, mc = [az[j]*(-1 if sign=="-" else 1) for j,sign in zip(ids,form+"+")]
        la,lb,lc = [ell[j] for j in ids]
        code = 0
        for L in range(2,7):
            if any(magnetic(la,ma,lb,mb,J) and magnetic(J,ma+mb,lc,mc,L)
                   for J in range(abs(la-lb),la+lb+1)):
                code |= 1<<L
        assert code == row.magnetic_mask,(row,code)


def xy(z):
    return np.column_stack((z.real,z.imag))


def fixed_pairs(cat, meta, mapping, w):
    reports=[]
    for label,path in [("primary_quadratic",DATA/"atlas_quadratic_tracks.csv"),
                       ("all_spin_quadratic",DATA/"atlas_full_branch_window"/"quadratic_tracks.csv")]:
        tab=pd.read_csv(path,float_precision="round_trip")
        errors=[]
        for r in tab.itertuples(index=False):
            row=cat.iloc[r.product_id]
            j=mapping[r.chi]
            wt=w[abs(r.target_id),j]
            if r.target_id<0:
                wt=-wt.conjugate()
            b=w[row.b,j]
            if row.form_code==1:
                b=-b.conjugate()
            d=w[row.a,j]+b-wt
            errors.append((abs(d-complex(r.delta_re,r.delta_im)),abs(abs(d/wt.imag)-r.q)))
        assert max(np.max(errors,axis=0))<4e-10
        reports.append((label,len(tab),*np.max(errors,axis=0)))
    ids=meta[(meta.family=="Sch")&(meta.l==2)&(meta.m==2)].set_index("n").id
    cubic=pd.read_csv(DATA/"named_detunings.csv",float_precision="round_trip")
    channel={1:(0,0,0),2:(0,1,0),3:(0,1,1)}
    errors=[]
    for r in cubic.itertuples(index=False):
        j=mapping[r.chi]
        a,b,c=channel[r.target_n]
        wt=w[ids[r.target_n],j]
        d=w[ids[a],j]+w[ids[b],j]-w[ids[c],j].conjugate()-wt
        errors.append((abs(d-complex(r.Re_Delta,r.Im_Delta)),abs(abs(d/wt.imag)-r.q)))
    assert max(np.max(errors,axis=0))<5e-12
    reports.append(("named_cubic",len(cubic),*np.max(errors,axis=0)))
    pd.DataFrame(reports,columns=["table","rows","max_complex_error","max_q_error"]).to_csv(
        DATA/"fixed_track_readback.csv",index=False)


def main(full_branch_window=False):
    meta = pd.read_csv(DATA/"atlas_modes.csv")
    cat = pd.read_csv(DATA/"atlas_products.csv.gz")
    destination=DATA/"atlas_full_branch_window" if full_branch_window else DATA
    index=destination/"coverage.csv" if full_branch_window else DATA/"atlas_coverage.csv"
    cov = pd.read_csv(index,float_precision="round_trip")
    ell = np.r_[0,meta.l]
    az = np.r_[0,meta.m]
    f = cat.form_code.to_numpy()
    assert np.array_equal(cat.product_id,np.arange(len(cat)))
    assert not cat.duplicated(["form_code","a","b","c"]).any()
    aa,bb,cc=(cat[x].to_numpy() for x in ["a","b","c"])
    sb = np.where(np.isin(f, (1,4)),-1,1)
    sc = np.where(np.isin(f, (3,4)),-1,1)
    assert np.array_equal(az[aa]+sb*az[bb]+sc*az[cc],cat.m)
    check_masks(cat,ell,az)
    grid_lookup = {v:i for i,v in enumerate(cov.chi)}
    w = np.full((len(ell),len(cov)), complex(np.nan,np.nan))
    w[0] = 0j
    for mode in meta.itertuples(index=False):
        for r in pd.read_csv(DATA/mode.source,float_precision="round_trip").itertuples(index=False):
            j=grid_lookup[r.chi]
            assert r.Re>0 and r.Im<0
            w[mode.id,j]=complex(r.Re,r.Im)
    if full_branch_window:
        full=pd.read_csv(DATA/"branch_extended_tracks.csv",float_precision="round_trip")
        ids={(r.l,r.m,r.n):r.id for r in meta.itertuples(index=False) if r.family=="ZDM"}
        for r in full.itertuples(index=False):
            if (r.l,r.m,r.k) in ids and r.chi<.975:
                w[ids[r.l,r.m,r.k],grid_lookup[r.chi]]=complex(r.Re,r.Im)
    # The stored catalog uses one Schwarzschild frequency per (l,n).
    for mode in meta.itertuples(index=False):
        if mode.family=="Sch":
            ref=meta[(meta.l==mode.l)&(meta.n==mode.n)&(meta.m==0)&(meta.family=="Sch")].iloc[0]
            assert abs(w[mode.id,0]-w[ref.id,0])<1e-12
            w[mode.id,0]=w[ref.id,0]
    if full_branch_window:
        # Equal Schwarzschild poles across m can have distinct k, but identical
        # radial ancestry n. Use that independently tabulated n to recover ties.
        ancestry={(r.l,r.m,r.k):r.schwarzschild_n for r in full.itertuples(index=False) if r.chi==0}
        radial={}
        for mode in meta.itertuples(index=False):
            n=mode.n if mode.family=="Sch" else ancestry[mode.l,mode.m,mode.n]
            key=(mode.l,n)
            representative=radial.setdefault(key,w[mode.id,0])
            assert abs(w[mode.id,0]-representative)<1e-12
            w[mode.id,0]=representative
        fixed_pairs(cat,meta,grid_lookup,w)
    outrows=[]
    total_m=cat.m.to_numpy()
    masks=cat.magnetic_mask.to_numpy()
    for row in cov.itertuples(index=False):
        j=row.grid_id
        freq=w[:,j]
        active=np.isfinite(freq)
        is_parent=(ell>=2)&(ell<=4)&active
        counts=predicted_counts(az[is_parent])
        tab=pd.read_csv(DATA/row.filename,float_precision="round_trip")
        p=tab.product_id.to_numpy()
        assert np.array_equal(np.flatnonzero(active[aa]&active[bb]&active[cc]),p)
        assert counts==np.bincount(f[p],minlength=5).tolist()
        t=tab.target_id.to_numpy()
        tp=tab.positive_target_id.to_numpy()
        assert np.all(t!=0) and np.all(tp>0)
        mt=total_m[p]
        assert np.array_equal(mt,np.sign(t)*az[abs(t)]) and np.array_equal(mt,az[tp])
        om=freq[aa[p]]+np.where(sb[p]>0,freq[bb[p]],-np.conj(freq[bb[p]]))
        om+=np.where(sc[p]>0,freq[cc[p]],-np.conj(freq[cc[p]]))
        wt=np.where(t>0,freq[abs(t)],-np.conj(freq[abs(t)]))
        dd=om-wt
        q=np.abs(dd)/(-wt.imag)
        err_d=float(max(abs(dd-(tab.delta_re+1j*tab.delta_im))))
        err_q=float(max(abs(q-tab.q)))
        dm=abs(dd)
        dp=abs(om-freq[tp])
        maxdist=0.
        for m in (0,2,4):
            im=np.flatnonzero(mt==m)
            cm=masks[p[im]] if j==0 else np.full(len(im),127)
            for mask in np.unique(cm):
                jj=im[cm==mask]
                allowed=active&(ell>=2)&((mask & (1 << ell))!=0)
                assert np.all((mask & (1<<ell[abs(t[jj])]))!=0)
                pos=freq[allowed&(az==m)]
                neg=-freq[allowed&(az==-m)].conj()
                xp=xy(om[jj])
                near=cKDTree(xy(np.r_[pos,neg])).query(xp)[0]
                only_pos=cKDTree(xy(pos)).query(xp)[0]
                maxdist=max(maxdist,max(abs(near-dm[jj])),max(abs(only_pos-dp[jj])))
        assert max(err_d,err_q,maxdist)<2e-11,(j,err_d,err_q,maxdist)
        outrows.append([j,row.chi,len(p),*counts,err_d,err_q,maxdist])
        if j%10==0:
            print(j,len(p),flush=True)
    with (destination/"atlas_readback.csv").open("w",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["grid_id","chi","rows",*FORMS,"max_delta_error","max_q_error",
                         "max_signed_or_positive_nearest_distance_error"])
        writer.writerows(outrows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-branch-window",action="store_true")
    main(parser.parse_args().full_branch_window)
