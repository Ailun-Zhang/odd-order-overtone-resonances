"""Rebuild data/eikonal_comparison.csv using Leaver's continued fractions for the Kerr frequencies.

Run from the project root with python -B work/eikonal/check_eikonal.py.
The spin continuation identifies the two least-damped prograde l=m poles.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from pathlib import Path
import csv
import sys

sys.dont_write_bytecode = True
import mpmath as mp
import numpy as np
from photon_action import equatorial, inclined
from ringdown import frequency

DATA = Path(__file__).resolve().parents[2] / "data"
REPORT_SPINS = {0.0, 0.7, 0.9, 0.99, 0.999}
TRACK = (0.0, .2, .4, .55, .7, .8, .85, .9, .93, .95, .97, .98, .985,
         .99, .993, .995, .997, .998, .999)


def mode_pair(ell, spin):
    length = ell + .5
    # Solving from independent eikonal seeds at large ell avoids jumping
    # several line widths in spin continuation.
    if ell < 6 and spin == 0.0:
        known = {2: (.37367-.08896j, .34671-.27391j),
                 3: (.59944-.09270j, .58264-.28130j),
                 4: (.80918-.09416j, .79663-.28433j)}
        return known[ell]
    _, u, g, b, c = inclined(mp.mpf(str(spin)), mp.mpf(ell)/length)
    return [complex(length*u+b*(n+.5)**2/length, -(n+.5)*g+c*(n+.5)**3/length**2)
            for n in (0, 1)]


def main():
    mp.mp.dps = 38
    rows = []
    for ell in (2, 3, 4, 8, 16, 32):
        length = ell + .5
        old = None
        for spin in (TRACK if ell < 6 else sorted(REPORT_SPINS)):
            gap = np.sqrt((1 - spin)*(1 + spin))
            kappa = gap / (2 * (1 + gap))
            depth = int(max(420, 20 / kappa))
            if old is None or ell >= 6 or spin >= .97:
                if ell < 6 and spin >= .97:
                    from ringdown import angular_eigenvalue
                    delta = np.sqrt(7*ell**2/4 - 2.25 - angular_eigenvalue(ell, ell/2, 20).real)
                    guesses = [ell / 2 - kappa*(delta+1j*(n+.5)) for n in (0, 1)]
                else:
                    guesses = mode_pair(ell, spin)
            else:
                guesses = old
            found = [frequency(spin, ell, n, seed, depth, 22)
                     for n, seed in enumerate(guesses)]
            if spin in REPORT_SPINS:
                refined = [frequency(spin, ell, n, freq, 2*depth, 29)
                           for n, freq in enumerate(found)]
                change = max(abs(f-g) for f,g in zip(refined, found))
                w0,w1 = refined
                assert change < 1e-8 and 2.7 < w1.imag/w0.imag < 3.3, (ell, spin, found, change)
                d = 2*w0-w0.conjugate()-w1
                z = mp.mpf(str(spin))
                r, u, g, b, c = inclined(z, mp.mpf(ell)/length)
                re, ue, ge, be, ce = equatorial(z)
                inc = complex(-2*b/length, -3*c/length**2)
                eq = complex(-2*be/length, -3*ce/length**2)
                rows.append(dict(chi=spin,ell=ell,mu=ell/length,
                                 orbit_r=float(r),u=float(u),gamma=float(g),b=float(b),c=float(c),
                                 equatorial_gamma=float(ge),equatorial_b=float(be),equatorial_c=float(ce),
                                 omega0_re=w0.real,omega0_im=w0.imag,omega1_re=w1.real,omega1_im=w1.imag,
                                 delta_re=d.real,delta_im=d.imag,exact_gap_over_gamma1=abs(d)/-w1.imag,
                                 wkb_delta_re=inc.real,wkb_delta_im=inc.imag,
                                 wkb_gap_over_wkb_gamma1=float(abs(inc)/(1.5*g)),
                                 equatorial_delta_re=eq.real,equatorial_delta_im=eq.imag,
                                 equatorial_gap_over_wkb_gamma1=float(abs(eq)/(1.5*ge)),
                                 depth_doubling_change=change))
                print(ell, spin, f"{abs(d)/-w1.imag:.6g}", f"{abs(inc)/(1.5*float(g)):.6g}",flush=True)
                found = refined
            old = found
    with (DATA / "eikonal_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

