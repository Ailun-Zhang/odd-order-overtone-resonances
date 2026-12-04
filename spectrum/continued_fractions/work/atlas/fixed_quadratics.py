"""Extend every grid-winning quadratic triplet to zero spin and fit its detuning."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys

import numpy as np

from build_atlas import Catalog, DATA, ROOT, Spectrum, quadratic_tracks, write_rows

sys.path.insert(0, str(ROOT/"work"/"solver"))
from leaver import solve


def main():
    spec = Spectrum()
    chi = spec.chi
    cat = Catalog(spec)
    with (DATA/"atlas_rankings.csv").open(newline="") as f:
        ranks = [dict(r, rank=int(r["rank"]), product_id=int(r["product_id"]),
                      target_id=int(r["target_id"]), chi=float(r["chi"])) for r in csv.DictReader(f)]
    pairs = [(r["product_id"],r["target_id"]) for r in ranks
             if r["rank"] == 1 and r["group"] == "order2" and r["gate"].startswith("primary")]
    ids = set().union(*({int(cat.a[p]),int(cat.b[p]),abs(t)} for p,t in pairs))
    ext = { (m.l,m.m,m.n): m.id for m in spec.modes[1:] if m.id in ids and m.family != "Sch" }
    w, A = spec.w.copy(), spec.A.copy()
    more = []
    def import_row(i,r):
        k = int(np.argmin(abs(chi-float(r["chi"]))))
        if abs(chi[k]-float(r["chi"])) > 2e-12 or np.isfinite(w[i,k]):
            return
        w[i,k] = complex(float(r["Re"]),float(r["Im"]))
        A[i,k] = complex(float(r["A_re"]),float(r["A_im"]))
    with (DATA/"branch_tracks.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = tuple(int(r[x]) for x in ("l","m","k"))
            if key in ext:
                import_row(ext[key],r)
    if (6,2,3) in ext:
        with (DATA/"quadratic_target_extension.csv").open(newline="") as f:
            for r in csv.DictReader(f):
                import_row(ext[6,2,3],r)
    for (l,m,n), i in ext.items():
        if np.isfinite(w[i]).all():
            continue
        known = np.flatnonzero(np.isfinite(w[i]))
        first = int(known[0])
        prev_x,prev,z,a = chi[first+1],w[i,first+1],w[i,first],A[i,first]
        x = chi[first]
        # The verified initial root anchors this lower-spin trajectory.
        for j in range(first-1,-1,-1):
            while x-chi[j] > 1e-13:
                xnew = max(chi[j],x-.005)
                pred = z + (z-prev)*(xnew-x)/(x-prev_x)
                inversion = max(n,round(abs(z.imag)/.205))
                candidate, b = solve(l,m,n,xnew,pred,a,N=1800,rinv=inversion)
                if abs(candidate-pred) > .015:
                    raise ArithmeticError(f"Branch jump for {l,m,n} at {xnew}")
                prev_x,prev,x,z,a = x,z,xnew,candidate,b
            z2,b = solve(l,m,n,x,z,a,N=4000,rinv=inversion+2)
            if abs(z-z2) > 1e-9:
                raise ArithmeticError(f"Depth shift for {l,m,n} at {x}: {z-z2}")
            more.append(dict(l=l,m=m,k=n,chi=x,eps=spec.eps[j],Re=z2.real,Im=z2.imag,
                             A_re=b.real,A_im=b.imag,depth_inversion_shift=abs(z-z2)))
            z,a,w[i,j],A[i,j] = z2,b,z2,b
    write_rows(DATA/"atlas_quadratic_target_extensions.csv",more,
               ["l","m","k","chi","eps","Re","Im","A_re","A_im","depth_inversion_shift"])
    tracks = quadratic_tracks(spec,cat,ranks,extended=w)
    write_rows(DATA/"atlas_quadratic_tracks.csv",tracks)
    fits = []
    for p,t in sorted(set(pairs)):
        rr = [r for r in tracks if r["product_id"] == p and r["target_id"] == t]
        for limit in (.018,.010):
            selected = [r for r in rr if r["eps"] <= limit]
            e = np.array([r["eps"] for r in selected])
            y = np.array([complex(r["delta_re"],r["delta_im"]) for r in selected])
            power, logamp = np.polyfit(np.log(e),np.log(abs(y)),1)
            phase = np.vdot(e**power,y)
            coefficient = np.exp(logamp)*phase/abs(phase)
            d0,d1,d2 = np.polynomial.polynomial.polyfit(e,y,2)
            fits.append(dict(product_id=p,product=rr[0]["product"],target_id=t,target=rr[0]["target"],
                             eps_min=min(e),eps_max=max(e),points=len(e),p_abs=power,
                             C_re=coefficient.real,C_im=coefficient.imag,
                             constant_re=d0.real,constant_im=d0.imag,
                             linear_re=d1.real,linear_im=d1.imag,
                             quadratic_re=d2.real,quadratic_im=d2.imag))
    write_rows(DATA/"atlas_quadratic_fits.csv",fits)
    if not all(np.isfinite(r["delta_re"]) for r in tracks):
        raise ValueError("missing fixed quadratic detunings")
    print(f"{len(ext)} supplementary mode keys, {len(more)} new low-spin target roots, "
          f"{len(tracks)} full-grid fixed-pair rows, {len(fits)} fits")


if __name__ == "__main__":
    main()
