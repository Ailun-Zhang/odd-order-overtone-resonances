"""All-spin overlay for the 25 independently continued near-horizon branches."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from itertools import combinations

import numpy as np

from build_atlas import (Catalog, DATA, FORMS, REPORT_SPINS, Spectrum, compressed_table,
                         nearest, oriented, quadratic_tracks, ranked, write_rows)


def extend_spectrum(spec):
    """Overlay verified positive-m low-spin rows and snap spherical degeneracies."""
    source = DATA / "branch_extended_tracks.csv"
    extra = {(a.l, a.m, a.n): a.id for a in spec.modes[1:] if a.family != "Sch"}
    with source.open(newline="") as f:
        for r in csv.DictReader(f):
            key = tuple(int(r[k]) for k in ("l","m","k"))
            if key not in extra:
                continue
            i = extra[key]
            x = float(r["chi"])
            j = int(np.argmin(abs(spec.chi-x)))
            if abs(spec.chi[j]-x) > 2e-12:
                continue
            w = complex(float(r["Re"]),float(r["Im"]))
            if np.isfinite(spec.w[i,j]):
                if abs(spec.w[i,j] - w) > 1e-7:
                    raise ArithmeticError(f"Conflicting continuation for {key} at {x}.")
                continue
            spec.w[i,j] = w
            spec.A[i,j] = complex(float(r["A_re"]),float(r["A_im"]))
    if not np.isfinite(spec.w).all():
        raise ValueError("The near-horizon branch tracks do not cover all grid points.")
    groups = []
    for l in range(2,7):
        representatives = []
        for a in (b for b in spec.modes[1:] if b.l == l):
            w = spec.w[a.id,0]
            rep = next((rep for rep in representatives if abs(spec.w[rep,0]-w) < 1e-8),a.id)
            if rep == a.id:
                representatives.append(rep)
            residual = abs(w-spec.w[rep,0])
            spec.w[a.id,0] = spec.w[rep,0]
            groups.append(dict(mode_id=a.id,l=a.l,m=a.m,n=a.n,family=a.family,
                               radial_representative_id=rep,Re=spec.w[rep,0].real,
                               Im=spec.w[rep,0].imag,frequency_adjustment=residual))
    for a,b in combinations(spec.modes[1:],2):
        if (a.l,a.m) == (b.l,b.m) and np.any(abs(spec.w[a.id]-spec.w[b.id]) < 2e-8):
            raise ArithmeticError(f"Duplicate same-(l,m) roots in all-spin window: {a} versus {b}")
    return groups


def check_samples(spec,cat,j,om,hit):
    """Brute-force all allowed signed targets for reproducible random products."""
    w = spec.w[:,j]
    t,pos,delta,q = hit
    checked = np.random.default_rng(98750+j).choice(len(cat.ids),600,replace=False)
    de = qe = dist_err = pos_err = 0.
    for p in checked:
        ids=(cat.a[p],cat.b[p],cat.c[p])
        form=FORMS[cat.form[p]]
        omega=sum(w[i] if sign=="+" else -w[i].conjugate() for i,sign in zip(ids,form))
        targets = spec.targets(int(cat.m[p]))
        if j == 0:
            targets = [i for i in targets if cat.magnetic[p] & (1 << int(spec.l[abs(i)]))]
        minimum = min(abs(omega-oriented(w,i)) for i in targets)
        positive = min(abs(omega-w[i]) for i in targets if i > 0)
        dw = omega-oriented(w,t[p])
        dpos = abs(omega-w[pos[p]])
        de = max(de,abs(dw-delta[p]))
        qe = max(qe,abs(abs(dw)/-oriented(w,t[p]).imag-q[p]))
        dist_err = max(dist_err,abs(abs(dw)-minimum))
        pos_err = max(pos_err,abs(dpos-positive))
    if max(de,qe,dist_err,pos_err) > 5e-13:
        raise ArithmeticError(f"Independent product sample failed at {j}.")
    return dict(chi=spec.chi[j],products=len(checked),max_delta_error=de,max_q_error=qe,
                max_nearest_distance_error=dist_err,max_positive_distance_error=pos_err)


def run():
    output=DATA/"atlas_full_branch_window"
    output.mkdir(exist_ok=True)
    spec=Spectrum()
    cat=Catalog(spec)
    groups=extend_spectrum(spec)
    write_rows(output/"schwarzschild_radial_groups.csv",groups)
    with (DATA/"atlas_coverage.csv").open(newline="") as f:
        coverage=list(csv.DictReader(f))
    with (DATA/"atlas_rankings.csv").open(newline="") as f:
        ranks=[dict(r,rank=int(r["rank"]),product_id=int(r["product_id"]),
                    target_id=int(r["target_id"]),chi=float(r["chi"]))
               for r in csv.DictReader(f) if float(r["chi"])>=.975 and r["gate"].startswith("primary")]
    checks,named=[],[]
    ids={(a.l,a.m,a.n):a.id for a in spec.modes if a.family=="Sch"}
    names=[]
    for a,b,c,t in [(0,0,0,1),(0,1,0,2),(0,1,1,3)]:
        ia,ib,ic,it=(ids[2,2,n] for n in (a,b,c,t))
        p=np.flatnonzero((cat.form==3)&(cat.a==ia)&(cat.b==ib)&(cat.c==ic)).item()
        names.append((p,it))
    for j,x in enumerate(spec.chi):
        w=spec.w[:,j]
        om=cat.frequency(w)
        if x>=.975:
            for p,it in names:
                d=om[p]-w[it]
                named.append(dict(chi=x,product_id=p,fixed_target_id=it,delta_re=d.real,
                                  delta_im=d.imag,q=abs(d)/(-w[it].imag)))
            continue
        gate="magnetic" if x==0 else "all"
        hit=nearest(spec,cat,w,om,gate)
        t,pos,d,q=hit
        if not np.all(t) or not np.isfinite(q).all():
            raise ArithmeticError("Missing target in all-spin catalogue.")
        path=output/f"spin_{j:03d}.csv.gz"
        compressed_table(path,dict(product_id=cat.ids,target_id=t,delta_re=d.real,
                                   delta_im=d.imag,q=q,positive_target_id=pos))
        cov=coverage[j]
        cov.update(filename=path.relative_to(DATA).as_posix(),parents=len(spec.parent),
                   finite_product_rows=len(cat.ids),products_with_allowed_target=int(np.sum(t!=0)))
        for m in (0,2,4):
            tids=spec.targets(m)
            cov[f"positive_targets_m{m}"]=sum(i>0 for i in tids)
            cov[f"mirror_targets_m{m}"]=sum(i<0 for i in tids)
        for f,form in enumerate(FORMS):
            cov[f"form_{form}"]=int(np.sum(cat.form==f))
        tab=ranked(spec,cat,j,gate,om,hit,many=any(abs(x-s)<1e-12 for s in REPORT_SPINS))
        for r in tab:
            r["gate"]="primary_"+gate
        ranks.extend(tab)
        checks.append(check_samples(spec,cat,j,om,hit))
        for p,it in names:
            exact=w[cat.a[p]]+w[cat.b[p]]-w[cat.c[p]].conjugate()-w[it]
            if abs(exact-(om[p]-w[it]))>1e-15:
                raise ArithmeticError("Named cubic source identity failed.")
            named.append(dict(chi=x,product_id=p,fixed_target_id=it,delta_re=exact.real,
                              delta_im=exact.imag,q=abs(exact)/(-w[it].imag)))
    ranks.sort(key=lambda r:(r["chi"],r["group"],r["rank"]))
    write_rows(output/"coverage.csv",coverage)
    write_rows(output/"rankings.csv",ranks)
    write_rows(output/"named.csv",named)
    write_rows(output/"sample_checks.csv",checks)
    write_rows(output/"quadratic_tracks.csv",quadratic_tracks(spec,cat,ranks))
    print(f"{sum(int(r['finite_product_rows']) for r in coverage)} rows across 53 spins; "
          f"{sum(r['products'] for r in checks)} low-spin samples independently checked")


if __name__ == "__main__":
    run()
