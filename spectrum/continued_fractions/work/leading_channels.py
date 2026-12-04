"""Audit leading-pole matches among all positive-m near-horizon ladders, k<=3."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from itertools import combinations_with_replacement, product
from math import inf

from analyze_named import DATA, read


def main():
    angular = read(DATA/"extremal_angular.csv")
    delta = {(int(r["l"]),int(r["m"])): r["delta_re"]+1j*r["delta_im"] for r in angular}
    parents = [(l,m,k) for l in range(2,5) for m in range(1,l+1) for k in range(4)]
    targets = {m:[(l,m,k) for l in range(max(2,m),7) for k in range(4)] for m in (2,4)}
    def nu(j):
        l,m,k = j
        return -delta[l,m]-1j*(k+.5)
    rows, stats = [], []
    for form in ("++","+-","+++","++-","+--"):
        nplus, nminus = form.count("+"),form.count("-")
        count, matched, next_gap = 0,0,inf
        for plus,minus in product(combinations_with_replacement(parents,nplus),
                                  combinations_with_replacement(parents,nminus)):
            m = sum(x[1] for x in plus)-sum(x[1] for x in minus)
            if m not in targets:
                continue
            value = sum(map(nu,plus))-sum(nu(j).conjugate() for j in minus)
            for t in targets[m]:
                d = abs(value-nu(t))
                count += 1
                if d<1e-9:
                    rows.append([form, *["%d:%d:%d"%j for j in plus+minus], "%d:%d:%d"%t, d])
                    matched += 1
                else:
                    next_gap = min(d,next_gap)
        stats.append([form,count,matched,next_gap])
    with (DATA/"zdm_leading_matches.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["form","mode_a","mode_b","mode_c","target","scaled_residual"])
        for row in rows:
            if len(row)==5:
                row.insert(3,"")
            writer.writerow(row)
    with (DATA/"zdm_leading_counts.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["form","eligible_comparisons","leading_matches","smallest_other_abs_2Delta_over_eps"])
        w.writerows(stats)


if __name__ == "__main__":
    main()
