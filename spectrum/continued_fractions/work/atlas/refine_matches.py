"""Re-solve the coupled fractions around the closest interpolated finite-spin misses."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
import gzip
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from build_atlas import Catalog, DATA, FORMS, ROOT, Spectrum, write_rows

sys.path.insert(0, str(ROOT / "work" / "solver"))
from refine_grid import direct, direct_extra, load_grid


def pick(dense,full_window_low=False):
    fname = ("atlas_full_branch_window/accidental_dense.csv.gz" if full_window_low else
             "atlas_accidental_dense.csv.gz" if dense else "atlas_accidental_candidates.csv.gz")
    with gzip.open(DATA / fname, "rt", newline="") as file:
        rows = list(csv.DictReader(file))
    if dense:
        return rows
    selected = set()
    for i, row in enumerate(rows):
        q = float(row["q_spline"])
        d = abs(complex(float(row["delta_re_spline"]), float(row["delta_im_spline"])))
        interpolation_change = float(row["spline_minus_linear_abs"])
        if q < 1e-4 or d < .3*interpolation_change:
            selected.add(i)
    # Include both orders and each total m throughout the spin range.
    for lo, hi in [(0., .5), (.5, .9), (.9, .975), (.975, .99), (.99, .999), (.999, 1.)]:
        for order in [2, 3]:
            for m in [0, 2, 4]:
                group = [i for i, r in enumerate(rows) if lo <= float(r["chi"]) <= hi
                         and int(r["m"]) == m and r["product"].count("(") == order]
                selected.update(group[:2])
    return [rows[i] for i in sorted(selected)]


def initialize(dense,full_window_low=False):
    global spec, cat, interpolants, base_chi, base_depth, low_extras
    spec, interpolants = Spectrum(), {}
    low_extras=full_window_low
    supplement=None
    if full_window_low:
        from full_window import extend_spectrum
        extend_spectrum(spec)
        supplement=DATA/"atlas_full_branch_window"/"validation_nodes.csv.gz"
    base_chi, base_depth = spec.chi, spec.depth
    if dense:
        load_grid(spec,supplement)
    cat = Catalog(spec)
    us = np.arctanh(spec.chi)
    for mode in spec.modes[1:]:
        good = np.isfinite(spec.w[mode.id])
        if good.sum() >= 2:
            y = np.column_stack((spec.w[mode.id, good], spec.A[mode.id, good]))
            interpolants[mode.id] = CubicSpline(us[good], y)


def refine(row):
    pid, tid = int(row["product_id"]), int(row["target_id"])
    form = FORMS[cat.form[pid]]
    parent_ids = [cat.a[pid], cat.b[pid], cat.c[pid]][:len(form)]
    ids = set(parent_ids + [abs(tid)])
    lo, hi = np.arctanh([float(row["lo"]), float(row["hi"])])

    @lru_cache(None)
    def evaluate(u, mult=1):
        chi = np.tanh(u)
        ws = {}
        shifts = {}
        idx = min(max(1,np.searchsorted(base_chi,chi)),len(base_chi)-1)
        for ident in ids:
            mode = spec.modes[ident]
            w0, a0 = interpolants[ident](u)
            hint = base_depth[ident,idx-1:idx+1].max()
            tol = 8e-10 if mult == 1 else 3e-11
            if mode.family == "Sch":
                w, _, _, err = direct(mode.l, mode.m, mode.n, chi, w0, a0, tol=tol,
                                      depth_hint=hint)
            elif low_extras:
                from full_validation import extra_low
                w, _, _, err = extra_low(mode,chi,w0,a0,tol=tol)
            else:
                w, _, _, err = direct_extra(mode,chi,w0,tol=tol)
            if abs(w-w0) > .06:
                raise ArithmeticError(f"possible branch jump for {mode.label} at {chi}")
            ws[ident] = w
            shifts[ident] = err
        om = sum(ws[i] if sign == "+" else -ws[i].conjugate() for sign, i in zip(form, parent_ids))
        wt = ws[abs(tid)] if tid > 0 else -ws[abs(tid)].conjugate()
        return om-wt, wt, shifts[abs(tid)] + sum(shifts[i] for i in parent_ids)

    def gradient(u):
        grads = {i: interpolants[i](u,1)[0] for i in ids}
        om = sum(grads[i] if sign == "+" else -grads[i].conjugate() for sign, i in zip(form, parent_ids))
        wt = grads[abs(tid)] if tid > 0 else -grads[abs(tid)].conjugate()
        return om-wt

    record = dict(q_direct=None, chi_direct=None, delta_re=None, delta_im=None,
                  delta_depth_change=None, sum_mode_depth_changes=None, q_spline=float(row["q_spline"]),
                  chi_spline=float(row["chi"]), lo=float(row["lo"]), hi=float(row["hi"]),
                  product_id=pid, product=row["product"], m=row["m"], target_id=tid,
                  target=row["target"], status="ok")
    try:
        # The spline extremum seeds a Gauss–Newton local projection using
        # directly recomputed detunings and the interpolated tangential slope.
        u = np.clip(np.arctanh(record["chi_spline"]),lo,hi)
        for _ in range(6):
            d, wt, _ = evaluate(u)
            g = gradient(u)
            if abs(g) < 1e-12:
                break
            nxt = np.clip(u-(g.conjugate()*d).real/abs(g)**2,lo,hi)
            if abs(nxt-u) < 5e-10:
                break
            u = nxt
        else:
            result = minimize_scalar(lambda q: abs(evaluate(q)[0])**2, method="bounded",
                                     bounds=(lo, hi), options={"xatol": 2e-9})
            u = min((u,result.x),key=lambda q: abs(evaluate(q)[0]))
        d0, wt, bound = evaluate(u)
        d, wt, bound2 = evaluate(u, 2) if abs(d0) < 2e-5 else (d0,wt,bound)
        record.update(q_direct=abs(d)/(-wt.imag), chi_direct=np.tanh(u),
                      delta_re=d.real, delta_im=d.imag,
                      delta_depth_change=abs(d-d0),sum_mode_depth_changes=bound2)
    except (ArithmeticError, ValueError, FloatingPointError) as exc:
        record["status"] = str(exc)
    return record


def main(workers,dense,full_window_low):
    rows = pick(dense,full_window_low)
    print(f"{len(rows)} candidates selected for direct refinement", flush=True)
    if workers == 1:
        initialize(dense,full_window_low)
        direct = [refine(row) for row in rows]
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=initialize,initargs=(dense,full_window_low)) as pool:
            direct = list(pool.map(refine, rows, chunksize=4))
    direct.sort(key=lambda r: r["q_direct"] if r["q_direct"] is not None else np.inf)
    fname = ("atlas_full_branch_window/accidental_refined.csv" if full_window_low else
             "atlas_accidental_refined.csv")
    write_rows(DATA / fname, direct)
    print(f"{len(direct)} refined. {sum(x['status']!='ok' for x in direct)} failed.", flush=True)
    for row in direct[:8]:
        print(row["chi_direct"], row["q_direct"], row["product"], row["target"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--coarse",action="store_true")
    parser.add_argument("--full-window-low",action="store_true")
    args=parser.parse_args()
    main(args.workers,not args.coarse,args.full_window_low)
