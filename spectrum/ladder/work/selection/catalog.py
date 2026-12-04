"""Finite-spin Kerr pole catalog and comparison of low-overtone combination tones.

Run with Python 3.12 from any directory. Units are M_f = 1. The copied
Cook-Zalutskiy/Galerkin solver provides the recurrence and angular eigenvalue.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import itertools
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

from ringdown import frequency

DATA = Path(__file__).resolve().parents[2] / "data"
SPINS = [0., .2, .4, .55, .6, .692085, .7, .8, .85, .9, .93, .95, .97,
         .98, .985, .99, .993, .995, .997, .998, .999, .9995, .9999, .99995, .99999]
TABLE_SPINS = [0., .7, .9, .99, .999]
# Schwarzschild seeds only. All roots pass the frequency solver after refinement.
# For m=0 the lowest angular eigenvalue belongs to ell=2.
SEEDS = {
    2: [.374-.089j, .347-.274j, .301-.478j, .252-.705j, .208-.947j,
        .1693-1.1956j, .13325-1.4479j, .09282-1.70384j],
    3: [.599-.093j, .583-.281j, .551-.479j, .512-.690j, .470-.916j,
        .4314-1.1522j, .3977-1.3959j, .369-1.6438j],
    4: [.809-.094j, .797-.284j, .772-.479j],
}


def write_csv(filename, rows):
    with (DATA / filename).open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def track(m, ell, overtones, spins=SPINS):
    """Follow in sqrt(1-a), including intermediate points between tabulated spins."""
    history = []
    rows = []
    high = min(overtones) >= 5
    step = .005 if high else .023
    interior = {round(1-x*x, 12) for x in np.arange(.025, 1, step)
                if 0 < 1-x*x < max(spins)}
    for a in sorted(set(spins) | interior):
        x = math.sqrt(1-a)
        depth = max(600, int(40/math.sqrt((1-a)*(1+a))))
        if high:
            depth = max(depth, int(7000/(1+30*a)), int(100/math.sqrt(1-a)))
        if m == 0 and a > .995:
            depth = max(depth, int(105/math.sqrt(1-a)))
        found = {}
        for n in overtones:
            if not history:
                seed = SEEDS[ell][n]
            else:
                xprev, prev = history[-1]
                seed = prev[n]
                if len(history) >= 2:
                    xold, old = history[-2]
                    seed += (x-xprev)/(xprev-xold)*(prev[n]-old[n])
            w = frequency(a, m, n, seed, depth, 14)
            if a in spins:
                fine = frequency(a, m, n, w, 2*depth, 20)
                change = abs(fine-w)
                if change > 3e-8:
                    raise ArithmeticError(("increase depth", a, ell, m, n, change))
                w = fine
                rows.append(dict(chi=a, ell=ell, m=m, n=n, re=w.real, im=w.imag,
                                 depth=2*depth, angular_size=20, refinement_abs=change))
            found[n] = w
        damping = [-found[n].imag for n in overtones]
        mingap = min((abs(z-y) for z,y in itertools.combinations(found.values(), 2)), default=1)
        if mingap < 1e-7 or (not high and any(g1 >= g2 for g1, g2 in zip(damping, damping[1:]))):
            raise ArithmeticError(("wrong branch", a, ell, m, found))
        history.append((x, found))
    return rows


def gap_row(spin, label, omega, target):
    diff = omega - target
    return dict(chi=spin, product=label, source_re=omega.real, source_im=omega.imag,
                target_re=target.real, target_im=target.imag, delta_re=diff.real,
                delta_im=diff.imag, gamma_target=-target.imag, d=abs(diff)/(-target.imag))


def main():
    all_modes = []
    for ell, m, overtones in [(2, 2, range(5)), (3, 3, range(5)),
                              (4, 4, range(3)), (2, 0, range(1))]:
        all_modes.extend(track(m, ell, overtones))
        print("Tracked", ell, m, flush=True)
    for m in [2, 3]:
        all_modes.extend(track(m, m, range(5, 8), TABLE_SPINS))
        print("Tracked higher overtones", m, flush=True)
    write_csv("selection_poles.csv", all_modes)
    lookup = {(r["chi"], r["ell"], r["m"], r["n"]): complex(r["re"], r["im"]) for r in all_modes}
    simple, ranking = [], []
    for a in SPINS:
        def f(ell, m, n):
            return lookup[a, ell, m, n]

        for m in [2, 3]:
            w0, w1, w2 = [f(m, m, n) for n in range(3)]
            simple.append(gap_row(a, f"{m}{m}_cubic_000_to_1", 2*w0-w0.conjugate(), w1))
            simple.append(gap_row(a, f"{m}{m}_quintic_00000_to_2", 3*w0-2*w0.conjugate(), w2))
            if a not in TABLE_SPINS:
                continue
            for order in [3, 5]:
                q = order//2
                p = q+1
                for u1, c1 in itertools.product(range(p+1), range(q+1)):
                    omega = (p-u1)*w0 + u1*w1 - (q-c1)*w0.conjugate() - c1*w1.conjugate()
                    for nt in range(8):
                        row = gap_row(a, f"{u1},{c1}", omega, f(m,m,nt))
                        row.update(ell=m, m=m, order=order, unconjugated_n1=u1, conjugated_n1=c1,
                                   predicted_rung=u1+c1+q, target_n=nt)
                        ranking.append(row)
        w22, w221, w33, w44, wd = f(2,2,0), f(2,2,1), f(3,3,0), f(4,4,0), f(2,0,0)
        for label, omega, target in [
            ("22+33-conj33_to_221", w22+w33-w33.conjugate(), w221),
            ("220+220_to_440", 2*w22, w44),
            ("220+220_to_441", 2*w22, f(4,4,1)),
            ("220+221_to_442", w22+w221, f(4,4,2)),
            ("200+220+220-conj440_to_200", wd+2*w22-w44.conjugate(), wd),
        ]:
            simple.append(gap_row(a, label, omega, target))
    write_csv("detuning_vs_spin.csv", simple)
    ranking.sort(key=lambda r: (r["chi"], r["ell"], r["order"], r["d"]))
    for _, group in itertools.groupby(ranking, key=lambda r: (r["chi"], r["ell"], r["order"])):
        for rank, row in enumerate(group, 1):
            row["rank_in_search"] = rank
    write_csv("selection_products.csv", ranking)
    for a in TABLE_SPINS:
        for m, k in itertools.product([2, 3], [3, 5]):
            rows = [r for r in ranking if (r["chi"], r["m"], r["order"]) == (a, m, k)]
            top = sorted(rows, key=lambda r:r["d"])[:2]
            print(a, m, k, [(r["product"], r["target_n"], round(r["d"], 10)) for r in top])
    print("Maximum pole refinement",max(r["refinement_abs"] for r in all_modes))


if __name__ == "__main__":
    main()

