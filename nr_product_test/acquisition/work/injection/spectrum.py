"""Schwarzschild-connected (2,2,n) Kerr frequencies using the sibling Leaver solver.

Run with python -B work/injection/spectrum.py.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data'
CONTINUED_FRACTIONS_DIR = (_RELEASE_ROOT / 'spectrum/continued_fractions')
PAIR_DIR = (_RELEASE_ROOT / 'pair_and_models/pair')
sys.dont_write_bytecode = True
sys.path.insert(0, str(CONTINUED_FRACTIONS_DIR / 'work' / 'solver'))
from leaver import solve

SOURCE = 'https://pages.jh.edu/eberti2/ringdown/s2l2.dat'
ANCHORS = {6: .13325234024518915 - 1.447910626162038j,
           7: .0928223336702018 - 1.7038411722061355j}
REFERENCE_SPIN = .692085


@lru_cache(maxsize=64)
def _tracks_6_7_at(spin):
    """Track two adjacent fundamental gravitational branches from spin zero."""
    guesses = [(w, 4.+0j) for w in ANCHORS.values()]
    prev = np.array(list(ANCHORS.values()))
    max_step = 0.
    for chi in np.r_[0., np.linspace(0., spin, max(2, int(np.ceil(spin/.006))+1))[1:]]:
        updated = [solve(2, 2, n, chi, *seed, N=3600) for n, seed in zip(ANCHORS, guesses)]
        current = np.array([s[0] for s in updated])
        max_step = max(max_step, float(np.max(abs(current-prev))))
        assert np.all(np.diff(current.imag) < 0) and max_step < .07, (chi, current, prev)
        prev = current
        guesses = updated
    return tuple(guesses), max_step


@lru_cache(maxsize=64)
def _verified_modes(chi):
    if not 0 <= chi <= .95:
        raise ValueError('Single-track solver is validated for 0 <= chi <= .95.')
    with (PAIR_DIR / 'data' / 'qnm_22_tracks.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    nearest = min({float(r['chi']) for r in rows}, key=lambda x: abs(x-chi))
    short = [r for r in rows if float(r['chi']) == nearest]
    assert [int(r['n']) for r in short] == list(range(6))
    seeds = [(complex(float(r['omega_re']), float(r['omega_im'])), None) for r in short]
    # Near the 0305 spin this avoids repeating the full ancestry continuation for
    # the parameter-differencing runs. Every final root is re-solved at its own spin.
    if abs(chi-REFERENCE_SPIN) <= .01:
        deep, largest_step = _tracks_6_7_at(REFERENCE_SPIN)
    else:
        deep, largest_step = _tracks_6_7_at(chi)
    omega, depth_diff = [], []
    for n, (seed, angular) in enumerate([*seeds, *deep]):
        w, a = solve(2, 2, n, chi, seed, angular, N=3600)
        wh, _ = solve(2, 2, n, chi, w, a, N=7200)
        omega.append(wh)
        depth_diff.append(abs(wh-w))
    assert np.all(np.diff(np.imag(omega)) < 0) and max(depth_diff)<5e-9
    return np.array(omega), np.array(depth_diff), largest_step


def modes(chi):
    """Return n=0..7 in remnant-mass units, positive-real-frequency convention."""
    return _verified_modes(float(chi))[0].copy()


def main():
    # Two numeric rows from the author-maintained versionless public table,
    # observed via the web reader. Its HTTP server returned 403 to requests.
    # The local digest identifies this two-row transcription, not full HTTP bytes.
    source_path = DATA / 'raw' / 'berti_s2l2_rows_n6_n7.txt'
    rows = ('0.2665046804903783E+00  0.2895821252324076E+01  0.7789E-13    6\n'
            '0.1856446673404036E+00  0.3407682344412271E+01  0.7457E-12    7\n')
    source_path.write_bytes(rows.encode('ascii'))
    meta = dict(url=SOURCE, source_version='public unnumbered Schwarzschild table',
                rows='n=6 and n=7; transcription of the web reader; LF separators',
                sha256_excerpt=hashlib.sha256(source_path.read_bytes()).hexdigest(), bytes_excerpt=len(rows))
    (DATA / 'berti_seed_source.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
    for re, minus_im, _, index in np.loadtxt(source_path):
        assert abs(ANCHORS[int(index)]-complex(re,-minus_im)/2)<2e-15
    omega, change, max_step = _verified_modes(REFERENCE_SPIN)
    with (DATA / 'qnm_0305_injection.csv').open('w', encoding='utf-8', newline='') as f:
        wr = csv.writer(f)
        wr.writerow(('chi','n','omega_re','omega_im','depth_3600_to_7200_abs','max_ancestry_step_n6n7'))
        for n, w in enumerate(omega):
            wr.writerow((REFERENCE_SPIN, n, w.real, w.imag, change[n], max_step if n>=6 else ''))
    print(omega, change, max_step)


if __name__ == '__main__':
    main()
