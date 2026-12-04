"""Independent Kerr Leaver tests at fixed inclination m/L = 2/3 and m=0."""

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
from photon_action import inclined
from ringdown import frequency


def main():
    mp.mp.dps = 38
    rows = []
    for spin in (.7, .9):
        for mu in (mp.mpf(0), mp.mpf(2)/3):
            z = mp.mpf(str(spin))
            r, u, gamma, b, c = inclined(z, mu)
            # Independent angular resolution check for the derivatives of the action.
            higher = inclined(z, mu, order=48)
            assert max(abs(x-y) for x,y in zip((r,u,gamma,b,c),higher)) < 1e-18
            for ell in (4, 13, 31, 49):
                length = ell + .5
                m = int(mp.nint(mu * length))
                assert abs(m / length - float(mu)) < 1e-14
                pad = ell - max(2, abs(m))
                poles = []
                changes = []
                for n in (0, 1):
                    nn = n + .5
                    seed = complex(length*u+b*nn**2/length, -nn*gamma+c*nn**3/length**2)
                    w = frequency(spin, m, n, seed, 500, pad+24, ell)
                    w2 = frequency(spin, m, n, w, 1000, pad+32, ell)
                    changes.append(abs(w-w2))
                    poles.append(w2)
                assert max(changes) < 1e-9 and 2.7 < poles[1].imag/poles[0].imag < 3.3
                w0,w1 = poles
                d = 2*w0-w0.conjugate()-w1
                wkb = complex(-2*b/length, -3*c/length**2)
                rows.append(dict(chi=spin,ell=ell,m=m,mu=float(mu),gamma=float(gamma),
                                 b=float(b),c=float(c),delta_re=d.real,delta_im=d.imag,
                                 exact_gap_over_gamma1=abs(d)/-w1.imag,
                                 wkb_delta_re=wkb.real,wkb_delta_im=wkb.imag,
                                 wkb_gap_over_wkb_gamma1=float(abs(wkb)/(1.5*gamma)),
                                 depth_doubling_change=max(changes)))
                print(spin,ell,m,f"{abs(d)/-w1.imag:.6g}",f"{abs(wkb)/(1.5*float(gamma)):.6g}")
    data = Path(__file__).resolve().parents[2] / "data" / "eikonal_inclination.csv"
    with data.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

