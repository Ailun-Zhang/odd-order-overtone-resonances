'Frozen-source scalar Kerr scans on a diameter and a complex circle.'
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import argparse
import csv
import math
import os
from pathlib import Path
import sys
import time

for _threads in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_threads] = "1"
sys.dont_write_bytecode = True

import numpy as np
from numpy.polynomial import chebyshev

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "scan_profiles"
PATH_FRACTION = .24
CIRCLE_FRACTION = .19
CIRCLE_POINTS = 20
OFFSET_FRACTIONS = np.array([.025, .055, .10, .16, .23, .31, .41, .52, .67, .83, 1.])
PATH_NODES = np.r_[-OFFSET_FRACTIONS[::-1], OFFSET_FRACTIONS]


def ccols(name, value):
    return {name + "_re": value.real, name + "_im": value.imag}


def readc(row, name):
    return complex(float(row[name + "_re"]), float(row[name + "_im"]))


def rel(diff, reference):
    return abs(diff) / max(abs(reference), 1e-300)


def to_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".writing")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


class PoleFit:
    """Fit the analytic quantity q*z = R + q times a Chebyshev polynomial."""

    def __init__(self, q, z, ray, order=7, window=1.):
        self.ray = ray * window
        x = q / self.ray
        take = abs(x) <= 1. + 1e-11
        x, q, z = x[take], q[take], z[take]
        poly = chebyshev.chebvander(x, order)
        design = np.column_stack((np.ones(len(q)), x[:, None] * poly))
        target = q * z
        coeff = np.linalg.lstsq(design, target, rcond=None)[0]
        self.residue = coeff[0]
        self.reg_coeff = coeff[1:] / self.ray
        self.rms_rel = float(np.linalg.norm(design @ coeff - target) / np.linalg.norm(target))
        # Allow a free pole by eliminating p from z = P(q)/(q-p).
        zscale = abs(z).max()
        centered_design = np.column_stack((design, z / zscale))
        free_coeff = np.linalg.lstsq(centered_design, target, rcond=None)[0]
        self.center_offset = free_coeff[-1] / zscale

    def regular(self, q):
        return chebyshev.chebval(q / self.ray, self.reg_coeff)

    def profile(self, q):
        return self.residue / q + self.regular(q)


def circle_stats(q, z, delta):
    """Trapezoidal Cauchy integral and Laurent coefficients on a circle."""
    radius = float(abs(q).mean())
    u = q / radius
    residue = np.mean(q * z)
    coarse = np.mean(q[::2] * z[::2])
    if abs(delta) < .83 * radius:
        degree = min(15, len(u) - 3)
        regular = sum(np.mean(z * u**(-k)) * (delta / radius)**k for k in range(degree + 1))
    else:
        regular = complex(np.nan, np.nan)
    return residue, coarse, regular


def unpack(rows):
    q = np.array([readc(row, "q") for row in rows])
    z = np.array([readc(row, "z") for row in rows])
    return q, z


def analyze(rows, n):
    line = [row for row in rows if int(row["n"]) == n and row["sample"] == "diameter"]
    circle = [row for row in rows if int(row["n"]) == n and row["sample"] == "circle"]
    phys = next(row for row in rows if row["sample"] == "physical")
    delta = readc(phys,"q") if n == 1 else readc(phys,"omega")-readc(line[0],"pole")
    ray = readc(line[-1], "q")
    q, z = unpack(line)
    fit = PoleFit(q, z, ray)
    variants = [PoleFit(q, z, ray, order, win) for order, win in [(3, .52), (5, .67), (5, 1.), (7, .67)]]
    cres, ccoarse, creg = circle_stats(*unpack(circle), delta)
    residue = fit.residue
    metrics = {
        **ccols("residue", residue), "abs_residue": abs(residue),
        **ccols("circle_residue", cres), "circle_diameter_residue_rel": rel(cres-residue,residue),
        "circle_halfpoints_residue_rel": rel(ccoarse-cres,residue),
        "order_window_residue_max_rel": max(rel(test.residue - residue,residue) for test in variants),
        "order_window_5_7_residue_max_rel": max(rel(test.residue - residue,residue) for test in variants[1:]),
        "diameter_qz_fit_rms_rel": fit.rms_rel,
        **ccols("fitted_pole_offset", fit.center_offset), "abs_fitted_pole_offset": abs(fit.center_offset),
        "physical_distance_from_pole": abs(delta), "abs_pole_at_physical": abs(residue / delta),
    }
    if line[0].get("spectral_minus_cf_abs") not in (None, ""):
        metrics["spectral_minus_cf_abs"] = float(line[0]["spectral_minus_cf_abs"])
        metrics["spectral_center_method"] = line[0].get("spectral_center_method","spectral_secant")
        metrics["spectral_fallback_scatter"] = line[0].get("spectral_fallback_scatter",np.nan)
    if n == 1:
        raw = readc(phys, "z")
        pole = residue / delta
        reg = fit.regular(delta)
        metrics.update({
            **ccols("delta", delta), **ccols("z", raw), "abs_z": abs(raw),
            **ccols("delta_z", delta*raw), "abs_delta_z": abs(delta*raw),
            **ccols("minus_i_delta_z", -1j*delta*raw), **ccols("minus_i_residue", -1j*residue),
            **ccols("pole_at_physical", pole), **ccols("regular_at_physical", reg), "abs_regular": abs(reg),
            **ccols("physical_minus_pole", raw - pole),
            "pole_fraction_amplitude": abs(pole) / (abs(pole) + abs(reg)),
            "pole_over_abs_z": abs(pole)/abs(raw) if raw else np.nan,
            "reconstruction_abs_error": abs(raw - pole - reg), "reconstruction_rel_error": rel(raw - pole - reg,raw),
            "order_window_regular_max_rel": max(rel(test.regular(delta)-reg,reg) for test in variants),
            "order_window_5_7_regular_max_rel": max(rel(test.regular(delta)-reg,reg) for test in variants[1:]),
            "circle_vs_diameter_regular_rel": rel(creg-reg,reg),
            "abs_K_over_gamma1_unit_ratio": abs(residue)/(-readc(line[0], "pole").imag),
            "abs_Keff_over_gamma1_unit_ratio": abs(delta*raw)/(-readc(line[0], "pole").imag),
        })
    return fit, metrics


def independent_center(model,n):
    try:
        return complex(model.spectral_root(n)), getattr(model,"spectral_center_method","spectral_secant"), np.nan
    except RuntimeError:
        # The Schur complement at high degree has a binary64 noise floor.
        # Estimate the root scatter from independent small corrections, using
        # a frozen finite-difference slope over a resolved frequency step.
        from scipy.sparse.linalg import spsolve
        def schur(w):
            op = model.operator(w)
            high = spsolve(op[1:,1:], -op[1:,0].toarray().ravel())
            return (op[0,:] @ np.r_[1.,high])[0]
        h = model.d * 3e-5
        w = model.poles[n] + h*(2.3+1.1j)
        slope = (schur(w+h)-schur(w-h))/(2*h)
        estimates = []
        for j in range(9):
            w -= schur(w)/slope
            if j>=3:
                estimates.append(w)
        center = np.mean(estimates)
        return center, "spectral_schur_iterations", max(abs(np.asarray(estimates)-center))


def scan(model, a, nlist, m, vertex, radial):
    poles = np.asarray(model.poles, dtype=complex)
    drive = complex(model.omega_c)
    coordinate = getattr(model,"radial_coordinate","balanced_y" if hasattr(model,"y") else "leaver_x")
    base = {"m": m, "vertex": vertex, "a": a, "epsilon": math.sqrt((1-a)*(1+a)), "radial_N": radial,
            "radial_coordinate":coordinate}

    def sample(n, omega, sample_type, t, spacing):
        pole = poles[n]
        z = complex(model.z(omega) if vertex == "phi3" else model.z(omega, vertex=vertex))
        if not np.isfinite([z.real,z.imag]).all():
            raise ArithmeticError(f"Nonfinite field at a={a}, sample={sample_type}, omega={omega}")
        q = model.physical_delta if sample_type=="physical" and hasattr(model,"physical_delta") else omega-pole
        return {**base, "n": n, "sample": sample_type, "coordinate": t, "nearest_pole_spacing": spacing,
                **ccols("pole",pole), **ccols("omega",omega), **ccols("q",q),
                **ccols("z",z), **ccols("qz",q*z)}

    distances = abs(poles[:,None] - poles[None,:])
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    delta = getattr(model,"physical_delta",drive-poles[1])
    direction = delta / abs(delta)
    rows = [sample(1, drive, "physical", abs(delta) / (PATH_FRACTION * nearest[1]), nearest[1])]
    for n in nlist:
        spacing = nearest[n]
        ray = direction * PATH_FRACTION * spacing
        for t in PATH_NODES:
            rows.append(sample(n, poles[n]+t*ray, "diameter", t, spacing))
        for j in range(CIRCLE_POINTS):
            angle = 2*np.pi*(j+.27)/CIRCLE_POINTS
            rows.append(sample(n, poles[n]+np.exp(1j*angle)*CIRCLE_FRACTION*spacing, "circle", angle, spacing))
        fit, _ = analyze(rows, n)
        if hasattr(model, "spectral_root"):
            sw, method, scatter = independent_center(model,n)
            first = next(row for row in rows if row["n"] == n and row["sample"] == "diameter")
            first.update(ccols("independent_spectral_pole",sw))
            first["spectral_minus_cf_abs"] = abs(sw-poles[n])
            first["spectral_center_method"],first["spectral_fallback_scatter"] = method,scatter
        for row in rows:
            if row["n"] == n:
                q = readc(row, "q")
                row.update({**ccols("z_fit",fit.profile(q)), **ccols("z_regular_fit",fit.regular(q)),
                            **ccols("qz_fit",q*fit.profile(q))})
    return rows


def self_check():
    poles = np.array([.48-.10j,.47-.30j,.43-.51j])
    residues = np.array([.5+.2j,-.2+.3j,.1-.07j])

    class Fixture:
        omega_c = .48 - .29j

        def z(self, w):
            return np.sum(residues/(w-poles)) + (2j + .3*w)**2

    model = Fixture()
    model.poles = poles
    rows = scan(model, .7, [0,1,2], 2, "phi3", 0)
    for n in range(3):
        fit, metrics = analyze(rows,n)
        assert abs(fit.residue-residues[n]) < 3e-9
        assert abs(complex(metrics["circle_residue_re"],metrics["circle_residue_im"])-residues[n]) < 1e-12
        assert abs(fit.center_offset) < 5e-9
    _, metrics = analyze(rows,1)
    assert metrics["reconstruction_rel_error"] < 2e-7
    assert metrics["circle_vs_diameter_regular_rel"] < 2e-6
    print("Three-pole complex scan fixture passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--spins", nargs="+", type=float)
    parser.add_argument("--epsilon", nargs="+", type=float)
    parser.add_argument("--radial", nargs="+", type=int)
    parser.add_argument("--scaled-radial", type=float, nargs="+", help="N rounded up to a multiple of 16 above factor/sqrt(epsilon)")
    parser.add_argument("--targets", nargs="+", type=int, default=[0,1,2])
    parser.add_argument("--vertex", choices=["phi3","derivative"], default="phi3")
    parser.add_argument("--m", type=int, default=2)
    parser.add_argument("--multidomain", action="store_true", help="Use the geometrically partitioned multidomain solve; --radial is polynomial degree within each interval")
    parser.add_argument("--natural", action="store_true", help="With --balanced, use the regular dependent variable v=u/f")
    parser.add_argument("--balanced", action="store_true", help="Use the geometric-mean map and full Kerr long-double Leaver poles; scaled radial uses epsilon^(-1/4)")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if not (args.spins or args.epsilon) or not (args.radial or args.scaled_radial) or 1 not in args.targets or set(args.targets)-{0,1,2}:
        parser.error("Supply one or more spins, a radial resolution, and targets that include 1")
    sys.path.insert(0, str(ROOT / "work" / "solver"))
    from kerr_scalar import Solver
    if args.natural and not args.balanced:
        parser.error("--natural requires --balanced")
    if args.multidomain:
        if args.balanced or args.scaled_radial:
            parser.error("Multidomain uses --radial for subdomain degree")
        from domain_adapter import ScanDomain
        Solver = ScanDomain
    if args.balanced:
        from balanced import BalancedSolver
        Solver = BalancedSolver
    spins = sorted(set((args.spins or []) + [math.sqrt((1-e)*(1+e)) for e in args.epsilon or []]))
    for a in spins:
        eps = math.sqrt((1.-a)*(1.+a))
        choices = sorted(set((args.radial or []) + [max(64,16*math.ceil(k/(16*eps**(.25 if args.balanced else .5)))) for k in args.scaled_radial or []]))
        for radial in choices:
            run_one(Solver, a, radial, args)


def run_one(Solver, a, radial, args):
    start = time.monotonic()
    kwargs = {}
    if args.balanced:
        from deep_cf import get_poles
        kwargs["poles"] = get_poles(a,args.m)
        kwargs["natural"] = args.natural
    model = Solver(a, N=radial, m=args.m, **kwargs)
    if args.natural:
        model.radial_coordinate = "balanced_y_natural"
    rows = scan(model, a, args.targets,args.m,args.vertex,radial)
    slug = np.format_float_positional(a, trim="-").replace(".", "p")
    map_tag = {True:"_B",False:""}[args.balanced]
    if args.natural:
        map_tag = "_Bn"
    if args.multidomain:
        map_tag = "_D"
    to_csv(DATA/f"m{args.m}_{args.vertex}_a{slug}{map_tag}_N{radial}.csv",rows)
    f, metrics = analyze(rows,1)
    print(f"m={args.m} a={a:.10g} N={radial} |R|={abs(f.residue):.10g} "
          f"|z|={metrics['abs_z']:.8g} F={metrics['pole_fraction_amplitude']:.7f} "
          f"CauchyCheck={metrics['circle_diameter_residue_rel']:.2g} wall={time.monotonic()-start:.2f}s",flush=True)


if __name__ == "__main__":
    main()

