"""Reproduce the linear gravitational solver, manufactured scans, and source weights.

Run from the project root with Python 3.12:
    python -B work/resolvent/validate.py
Outputs under data/resolvent_* are independent of any physical cubic data.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import mpmath as mp
import numpy as np
from numpy.polynomial import Polynomial as Poly
from scipy.sparse.linalg import spsolve

from scan import complex_columns as cc
from scan import frequency_scan
import taylor_check
from zerilli import Resolvent, axial_pole, cheb_to_nodal, manufactured_source

DATA = Path(__file__).resolve().parents[2]/"data"
GUESSES = [.37367-.08896j, .34671-.27391j, .30105-.47828j]
FIXTURES = {"unit": Poly([1]), "zero": Poly([0, 1])}


def save(name, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    filename = DATA/("resolvent_"+name+".csv")
    with filename.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def homogeneous_checks(poles_mp, drive, names):
    reference = [complex(p) for p in poles_mp]
    shallow = [axial_pole(2, n, w, depth=320, dps=40) for n, w in enumerate(GUESSES)]
    poles_rows, tests = [], []
    for N in (32, 48, 64, 96, 128, 176):
        solver = Resolvent(order=N)
        for n, (guess, ref) in enumerate(zip(GUESSES, reference)):
            root = solver.spectral_pole(guess)
            poles_rows.append(dict(ell=2, parity="even", N=N, overtone_n=n,
                                   **cc("zerilli", root), **cc("axial_cf", ref),
                                   axial_cf_depth=1100, axial_cf_precision_digits=48,
                                   cf_depth_320_1100_abs=float(abs(shallow[n]-poles_mp[n])),
                                   abs_zerilli_minus_cf=abs(root-ref)))
            if N >=128:
                assert abs(root-ref)<4e-13
        for name, field in names.items():
            weighted = manufactured_source(2, "even", drive, field)
            B = solver.polynomial_rhs(weighted)
            field_values = field(solver.sigma)
            u = cheb_to_nodal(solver.solve_coefficients(drive, B))
            # Exercise the public sampling entry point separately, whose input
            # consists of values of the *unweighted* regular RHS.
            us = solver.solve(drive, lambda s: weighted(s)/solver.weight)
            tests.append(dict(fixture=name, N=N,
                              max_nodal_field_abs_error=float(np.max(abs(u-field_values))),
                              sampled_rhs_field_abs_error=float(np.max(abs(us-field_values))),
                              **cc("numerical_scri", u[0]), exact_scri=field(0)))
            assert max(abs(u-field_values))<8e-13
    save("poles", poles_rows)
    save("manufactured", tests)


def precision_checks(poles_mp, drive_mp, model):
    rows = []
    for name, field in FIXTURES.items():
        source = taylor_check.test_source(drive_mp, name)
        B = model.polynomial_rhs(manufactured_source(2, "even", complex(drive_mp), field))
        for depth in (400, 1000, 2300):
            row = dict(source="manufactured_"+name, horizon_depth=depth, decimal_precision=mp.mp.dps)
            fd = taylor_check.outgoing(drive_mp, source, depth)
            row.update(**cc("taylor_z_at_drive", complex(fd)), taylor_drive_abs_error=float(abs(fd-field(0))))
            test = poles_mp[1]+mp.mpc(".013", ".023")
            for key, w in (("off_axis", test),):
                tz = taylor_check.outgoing(w, source, depth)
                sz = model.outgoing(complex(w), B)
                row.update(**cc(key+"_omega", complex(w)), **cc(key+"_taylor_z", complex(tz)),
                           **cc(key+"_spectral_z", sz), **{key+"_abs_difference":abs(complex(tz)-sz)})
            for n, p in enumerate(poles_mp):
                rt = taylor_check.extrapolated_residue(p, source, depth)
                rs = model.algebraic_residue(complex(p), B)
                row.update(**cc(f"n{n}_taylor_R", complex(rt)), **cc(f"n{n}_spectral_R", rs),
                           **{f"n{n}_abs_difference":abs(complex(rt)-rs)})
                if depth == 2300:
                    assert abs(complex(rt)-rs)<3e-11
            rows.append(row)
    save("independent_taylor", rows)


def source_weights(N, poles, drive, highest_k):
    g = Resolvent(order=N)
    # Coefficients s_k of W(sigma)*S(sigma) in T_k(1-2 sigma).
    G = g.convert.T @ spsolve(g.operator(drive).T.tocsc(), np.ones(N+1))
    projected = []
    for pole in poles:
        A = g.operator(pole)
        bottom = A[1:, 1:]
        right = np.r_[1., spsolve(bottom, -A[1:, 0].toarray().ravel())]
        left = np.r_[1., spsolve(bottom.T.tocsc(), -A[0, 1:].toarray().ravel())]
        denom = left @ ((g.a1+2*pole*g.a2) @ right)
        projected.append(np.sum(right)*(g.convert.T @ left)/denom)
    return np.array([G, *projected])[:, :highest_k+1]


def main():
    mp.mp.dps = 48
    poles_mp = [axial_pole(2, n, w, 1100, mp.mp.dps) for n, w in enumerate(GUESSES)]
    drive_mp = 2*poles_mp[0]-poles_mp[0].conjugate()
    poles = [complex(p) for p in poles_mp]
    drive = complex(drive_mp)
    homogeneous_checks(poles_mp, drive, FIXTURES)
    model = Resolvent(order=176)
    scans, fits, sectors = [], [], []
    for name, field in FIXTURES.items():
        rhs = model.polynomial_rhs(manufactured_source(2, "even", drive, field))
        s, f, p = frequency_scan(model, rhs, poles, drive, "manufactured_"+name)
        scans.extend(s)
        fits.extend(f)
        sectors.extend(p)
    save("test_scan", scans)
    save("test_fit_stability", fits)
    save("test_selectivity", sectors)
    precision_checks(poles_mp, drive_mp, model)
    w128, w176 = (source_weights(N, poles, drive, 32) for N in (128, 176))
    rows = []
    for k in range(w176.shape[1]):
        row = dict(ell=2, parity="even", N=176, weighted_source_cheb_k=k)
        for i, key in enumerate(("z_at_drive", "R0", "R1", "R2")):
            row.update(**cc(key+"_weight", w176[i, k]),
                       **{key+"_N128_N176_relative":abs(w128[i,k]/w176[i,k]-1)})
        rows.append(row)
    save("source_functionals", rows)
    print(f"Validated {len(scans)} test scan rows, {len(fits)} fit diagnostics and {len(rows)} source-basis rows.")


if __name__ == "__main__":
    main()
