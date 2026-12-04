"""Continue the first four near-horizon pole labels from the extremal side."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import numpy as np
from angular_check import ROOT

GRID = np.genfromtxt(ROOT/'data/spin_grid.csv', delimiter=',',names=True)
MULTIPOLES = [(l,m) for l in range(2,5) for m in range(1,l+1)] + [(5,2),(5,4),(6,2),(6,4)]
OUTCOLS = ('l','m','k','chi','eps','Re','Im','A_re','A_im','cf_abs','depth','depth_shift','x_prediction_error')


def required_depth(eps, w):
    return max(350, int(40 / max(.002, eps*abs(w.real))))


def main():
    """Publish globally closed branches, keeping earlier converged root precision."""
    audit=ROOT/'data/branch_continuation_audit.csv'
    if not audit.exists():
        from audit_continuation import main as generate_audit
        generate_audit()
    dest=ROOT/'data/branch_tracks.csv'
    def key(row):
        return tuple(int(row[c]) for c in ('l','m','k'))+(float(row['chi']),)
    earlier={}
    if dest.exists():
        with dest.open(newline='') as f:
            earlier={key(r):r for r in csv.DictReader(f)}
    merged=[]
    with audit.open(newline='') as f:
        for r in csv.DictReader(f):
            old=earlier.get(key(r))
            if old and abs(complex(float(old['Re']),float(old['Im']))-
                           complex(float(r['Re']),float(r['Im'])))<2e-9:
                chosen=old
            else:
                chosen=r
            merged.append({c:chosen[c] for c in OUTCOLS})
    assert len({key(r) for r in merged})==len(merged)==52*len(GRID)
    tmp=dest.with_suffix('.part')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=OUTCOLS)
        writer.writeheader()
        writer.writerows(merged)
    tmp.replace(dest)


if __name__=='__main__':
    main()
