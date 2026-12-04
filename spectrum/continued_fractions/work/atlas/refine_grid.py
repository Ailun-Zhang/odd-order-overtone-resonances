"""Add three directly solved QNM spectra to each adjacent spin interval.

Only finite common branches at the endpoints are interpolated. All new frequencies
are direct roots; the interpolant merely supplies an initial guess.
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
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.interpolate import CubicSpline

from build_atlas import DATA, ROOT, Spectrum

sys.path.insert(0, str(ROOT / "work" / "solver"))
from leaver import angular, epsilon, residual, solve
sys.path.insert(0, str(ROOT / "work" / "branches"))
from near_radial import solve_x


def direct(l, m, n, chi, w0, a0, tol=8e-10, depth_hint=0):
    ep = epsilon(chi)
    depth = max(420, int(38/ep), int(depth_hint)//2)
    inv = min(depth // 4, n + max(0, round(3.5*abs(w0-.5*m)/ep)-10))
    w, a = w0, a0
    h = 1.3e-6 * min(1., max(ep, abs(w-.5*m)))
    def F(z, N, invert, seed):
        ang = angular(l, m, chi*z, seed)
        return residual(z, ang, chi, m, invert, N), ang
    for _ in range(6):
        f, a = F(w, depth, inv, a)
        fp = (F(w+h, depth, inv, a)[0] - F(w-h, depth, inv, a)[0])/(2*h)
        dw = -f/fp
        w += dw
        if abs(dw) < tol:
            break
    else:
        from polish import fit_root
        w, a, _, _ = fit_root(l, m, n, chi, w0, depth, inv)
    for retry in range(13):
        depth *= 2
        inv2 = inv + 1
        f, a = F(w, depth, inv2, a)
        fp = (F(w+h, depth, inv2, a)[0] - F(w-h, depth, inv2, a)[0])/(2*h)
        if not np.isfinite(fp) or fp == 0.:
            raise ArithmeticError(f"singular frequency derivative for {(l,m,n,chi)}")
        dw = -f/fp
        w += dw
        a = angular(l,m,chi*w,a)
        if abs(dw) <= tol and abs(F(w, depth, inv2, a)[0]/fp) <= tol:
            return w, a, depth, abs(dw)
        if retry >= 2 or (abs(dw) < 10*tol and depth > 15000):
            from polish import fit_root
            base, _, _, _ = fit_root(l, m, n, chi, w, depth//2, inv)
            wide, eig, _, _ = fit_root(l, m, n, chi, base, depth, inv2)
            if abs(wide-base) < tol:
                return wide, eig, depth, abs(wide-base)
        if abs(dw) > .005:
            w, a = solve(l, m, n, chi, w, a, rinv=inv2, N=depth)
        inv = inv2
    raise ArithmeticError(f"unconverged frequency {(l,m,n,chi,w,depth,dw)}")


def initialize():
    global spec
    spec = Spectrum()


def direct_extra(mode, chi, w0, tol=8e-10):
    ep = epsilon(chi)
    x0 = (w0-chi*mode.m/2)/ep
    depth = max(350, int(40/max(.002,ep*abs(w0.real))))
    x, _, err0 = solve_x(mode.l, mode.m, mode.n, chi, ep, x0, depth)
    for _ in range(5):
        depth *= 2
        y, A, err = solve_x(mode.l, mode.m, mode.n, chi, ep, x, depth, inversion=mode.n+1)
        change = ep*abs(y-x)
        if change < tol and err < 2e-6 and err0 < 2e-6:
            return chi*mode.m/2+ep*y, A, depth, change
        err0, x = err, y
    raise ArithmeticError(f"extra branch unconverged: {mode}, chi={chi}, seed={w0}, shift={change}")


def nodes(i):
    mode = spec.modes[i]
    u = np.arctanh(spec.chi)
    ok = np.isfinite(spec.w[i])
    s = CubicSpline(u[ok], np.column_stack((spec.w[i,ok], spec.A[i,ok])))
    rows = []
    for j in np.flatnonzero(ok[:-1] & ok[1:]):
        for k in (1,2,3):
            x = u[j] + (k/4)*(u[j+1]-u[j])
            chi = np.tanh(x)
            w0, a0 = s(x)
            hint = spec.depth[i,j:j+2].max()
            if mode.family == "Sch":
                w, a, N, change = direct(mode.l, mode.m, mode.n, chi, w0, a0, depth_hint=hint)
            else:
                w, a, N, change = direct_extra(mode, chi, w0)
            if abs(w-w0) > .04:
                raise ArithmeticError(f"possible branch jump {mode.label} at {chi}: {w-w0}")
            rows.append((i, j, k, chi, epsilon(chi), w.real, w.imag, a.real, a.imag, N, change,
                         abs(w-w0)))
    return rows


def load_grid(spec, supplement=None):
    n = 4*(len(spec.chi)-1)+1
    chi, eps = np.empty(n), np.empty(n)
    wf = np.full((len(spec.modes), n), np.nan + 1j*np.nan)
    Af = wf.copy()
    chi[::4], eps[::4] = spec.chi, spec.eps
    wf[:,::4], Af[:,::4] = spec.w, spec.A
    wf[0], Af[0] = 0., 0.
    inputs=[DATA / "atlas_validation_nodes.csv.gz"]
    if supplement is not None:
        inputs.append(supplement)
    for path in inputs:
        with gzip.open(path, "rt", newline="") as file:
            for r in csv.DictReader(file):
                i, col = int(r["id"]), int(r["interval"])*4 + int(r["quarter"])
                chi[col], eps[col] = float(r["chi"]), float(r["eps"])
                wf[i,col] = complex(float(r["Re"]),float(r["Im"]))
                Af[i,col] = complex(float(r["A_re"]),float(r["A_im"]))
    expected = np.isfinite(spec.w[:,:-1]) & np.isfinite(spec.w[:,1:])
    if not all(np.array_equal(np.isfinite(wf[:,k::4]), expected) for k in (1,2,3)):
        raise ValueError("incomplete dense spectra")
    spec.w, spec.A, spec.chi, spec.eps = wf, Af, chi, eps


def main(workers):
    original = Spectrum()
    idx = list(range(1,len(original.modes)))
    fields = ("id","interval","quarter","chi","eps","Re","Im","A_re","A_im","depth",
              "depth_inversion_shift","shift_from_coarse_spline")
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize) as pool:
        with gzip.open(DATA / "atlas_validation_nodes.csv.gz", "wt", newline="", compresslevel=1) as f:
            out = csv.writer(f)
            out.writerow(fields)
            for j, group in enumerate(pool.map(nodes,idx),1):
                out.writerows(group)
                if j % 20 == 0:
                    print(f"{j}/{len(idx)} mode tracks",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4)
    main(parser.parse_args().workers)
