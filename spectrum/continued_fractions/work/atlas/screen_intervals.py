"""Search all fixed product/pole pairs between spins for accidental complex zeros.

The cubic interpolates the computed modes in atanh(chi). Convex-hull coordinate
bounds on the relative cubic Bezier control points first reject impossible zeros.
For survivors we minimize the squared complex modulus exactly on the polynomial
segment by finding its stationary points. A candidate is an interpolation result.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from build_atlas import Catalog, DATA, Spectrum, TOTAL_M, oriented


def slopes(spec):
    u = np.arctanh(spec.chi)
    grad = np.full(spec.w.shape, np.nan + 1j*np.nan)
    for i, values in enumerate(spec.w):
        active = np.flatnonzero(np.isfinite(values))
        groups = np.split(active, np.where(np.diff(active) != 1)[0] + 1)
        for ix in groups:
            if len(ix) >= 2:
                grad[i, ix] = CubicSpline(u[ix], values[ix])(u[ix], 1)
    return u, grad


def bezier(spec, u, grad, j):
    h = (u[j+1] - u[j])/3
    return np.array([spec.w[:, j], spec.w[:, j] + h*grad[:, j],
                     spec.w[:, j+1] - h*grad[:, j+1], spec.w[:, j+1]])


def power_basis(b):
    return np.stack((b[0], 3*(b[1]-b[0]), 3*(b[2]-2*b[1]+b[0]),
                     b[3]-3*b[2]+3*b[1]-b[0]))


def closest(c):
    """Coefficients in ascending powers; all stationary points plus endpoints."""
    d = np.arange(1, len(c))*c[1:]
    deriv = np.polynomial.polynomial.polymul(c.conjugate(), d).real
    roots = np.polynomial.polynomial.polyroots(deriv)
    inner = roots.real[(abs(roots.imag) < 2e-8) & (roots.real >= 0.) & (roots.real <= 1.)]
    t = np.concatenate(([0., 1.], inner))
    vals = np.polynomial.polynomial.polyval(t, c)
    k = int(np.argmin(abs(vals)))
    return t[k], vals[k]


def run(data=DATA, output=DATA, dense=False, full_window_low=False):
    spec, out = Spectrum(data), Path(output)
    supplement=None
    if full_window_low:
        from full_window import extend_spectrum
        extend_spectrum(spec)
        out=out/"atlas_full_branch_window"
        supplement=out/"validation_nodes.csv.gz"
        dense=True
    if dense:
        from refine_grid import load_grid
        load_grid(spec,supplement)
    cat = Catalog(spec)
    u, grad = slopes(spec)
    rows = []
    fixed_pairs = 0
    extra=np.array([a.family not in ("Sch","sentinel") for a in spec.modes])
    extra_parent=extra[cat.a]|extra[cat.b]|extra[cat.c]
    for j in range(len(spec.chi) - 1):
        if full_window_low and spec.chi[j]>=.975:
            continue
        wbez = bezier(spec, u, grad, j)
        prod = np.array([cat.frequency(w) for w in wbez])
        for m in TOTAL_M:
            idx = np.flatnonzero((cat.m == m) & np.isfinite(prod).all(axis=0))
            p = prod[:, idx]
            xmin, xmax = np.min(p.real, axis=0), np.max(p.real, axis=0)
            ymin, ymax = np.min(p.imag, axis=0), np.max(p.imag, axis=0)
            extra_here=extra_parent[idx]
            for t in spec.targets(m):
                wb = oriented(wbez.T, t)
                if not np.isfinite(wb).all():
                    continue
                extra_only=full_window_low and not extra[abs(t)]
                fixed_pairs += int(extra_here.sum()) if extra_only else len(idx)
                # Each scalar coordinate stays inside its Bezier control range.
                pad = 4e-9 if dense else 0.
                ids = np.flatnonzero((xmin <= wb.real.max()+pad) & (xmax >= wb.real.min()-pad)
                                      & (ymin <= wb.imag.max()+pad) & (ymax >= wb.imag.min()-pad))
                if extra_only:
                    ids=ids[extra_here[ids]]
                if not len(ids):
                    continue
                cb = p[:, ids] - wb[:, None]
                hit = ((cb.real.min(axis=0) <= pad) & (cb.real.max(axis=0) >= -pad)
                       & (cb.imag.min(axis=0) <= pad) & (cb.imag.max(axis=0) >= -pad))
                wt_co = power_basis(wb)
                for local in np.flatnonzero(hit):
                    pid = int(idx[ids[local]])
                    f, delta = closest(power_basis(cb[:, local]))
                    chi = np.tanh(u[j] + f*(u[j+1] - u[j]))
                    wt = np.polynomial.polynomial.polyval(f, wt_co)
                    dlin = (1 - f)*cb[0, local] + f*cb[3, local]
                    rows.append(dict(chi=chi, lo=spec.chi[j], hi=spec.chi[j+1],
                                     fraction_rapidity=f, q_spline=abs(delta)/(-wt.imag),
                                     delta_re_spline=delta.real, delta_im_spline=delta.imag,
                                     spline_minus_linear_abs=abs(delta-dlin),
                                     product_id=pid, product=cat.label(pid, spec), m=m,
                                     target_id=t, target=spec.target_label(t)))
        if j % 10 == 0:
            print(f"interval {j+1}/{len(spec.chi)-1}, {len(rows)} candidates", flush=True)
    rows.sort(key=lambda r: r["q_spline"])
    name = ("accidental_dense.csv.gz" if full_window_low else
            "atlas_accidental_dense.csv.gz" if dense else "atlas_accidental_candidates.csv.gz")
    with gzip.open(out / name, "wt", newline="",
                   encoding="utf-8", compresslevel=1) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{fixed_pairs} fixed-pair intervals, {len(rows)} possible-origin bounding boxes.",
          flush=True)
    for row in rows[:8]:
        print(f"{row['chi']:.12g} {row['q_spline']:.3g} {row['product']} -> {row['target']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", action="store_true")
    parser.add_argument("--full-window-low",action="store_true")
    args=parser.parse_args()
    run(dense=args.dense,full_window_low=args.full_window_low)
