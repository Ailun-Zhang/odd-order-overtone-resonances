"""Purely linear norm conversion for a throat-normalized 220^2 220* -> 221 term.

Input spectrum.csv and fluxes.csv, output data/reflection_transfer.csv. The
system-specific interaction and its phase are independent of this norm ratio.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
import sys

sys.dont_write_bytecode = True

import numpy as np

from fluxes import ROOT, charges, matched
from ringdown import angular_eigenvalue


def main():
    data = ROOT / 'data'
    with (data/'spectrum.csv').open(encoding='utf-8-sig', newline='') as file:
        spectrum = list(csv.DictReader(file))
    with (data/'fluxes.csv').open(encoding='utf-8-sig', newline='') as file:
        parents = {float(row['epsilon']): row for row in csv.DictReader(file)}
    records = []
    for row in spectrum:
        e, spin = float(row['epsilon']), float(row['chi'])
        w = complex(float(row['w1_re']), float(row['w1_im']))
        angular = angular_eigenvalue(2, spin*w, 20)
        daughter = charges(e, w, angular)
        parent = parents[e]
        h0, h1 = np.sqrt(float(parent['H2_over_A2'])), np.sqrt(daughter['H2_over_A2'])
        b0 = complex(float(row['matched_b0_first_re']), float(row['matched_b0_first_im']))
        c0 = float(parent['matched_eps_H2_over_A2'])
        c1 = matched(b0, 1)['matched_eps_H2_over_A2']
        tplus = complex(daughter['T_plus_re'], daughter['T_plus_im'])
        records.append(dict(epsilon=e, H0_over_absA0=h0, H1_over_absA1=h1,
                            theta_H0_cubed_over_H1=h0**3/h1,
                            eps_theta_H0_cubed_over_H1=e*h0**3/h1,
                            matched_eps_theta_H0_cubed_over_H1=c0**1.5/np.sqrt(c1),
                            eps_H1_squared_over_absA1_squared=e*h1**2,
                            matched_eps_H1_squared_over_absA1_squared=c1,
                            Tplus1_abs_over_2eps_3half=abs(tplus)/(2*e)**1.5,
                            radial_TS_relative_error_1=daughter['radial_TS_relative_error'],
                            Tplus_relative_refinement_1=daughter['T_plus_relative_refinement'],
                            angular_TS_relative_error_1=daughter['angular_TS_relative_error']))
    for row in records:
        assert row['radial_TS_relative_error_1'] < 2e-4, row
        assert row['Tplus_relative_refinement_1'] < 2e-5, row
        assert row['angular_TS_relative_error_1'] < 2e-11, row
    with (data/'reflection_transfer.csv').open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    c0, c1 = (matched(0j, n)['matched_eps_H2_over_A2'] for n in (0, 1))
    print(f'{len(records)} rows. Without reflected pole shifts, C1={c1:.12g}, '
          f'epsilon*Theta={c0**1.5/np.sqrt(c1):.12g}.')
    print('Max daughter TS and refinement', max(r['radial_TS_relative_error_1'] for r in records),
          max(r['Tplus_relative_refinement_1'] for r in records))


if __name__ == '__main__':
    main()
