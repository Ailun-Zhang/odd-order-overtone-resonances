"Leading photon-orbit laws for scalar_kerr's scri-normalized scalar residues (M=1)."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from functools import lru_cache

import mpmath as mp


@lru_cache(maxsize=16)
def constants(spin, digits=48):
    """Return coefficients of |R_n|, |Delta| and |R1/Delta| in powers of L."""
    with mp.workdps(digits + 32):
        a = mp.mpf(str(spin))
        R = 2 * (1 + mp.cos(2 * mp.acos(-a) / 3))
        om = 2 / (mp.sqrt(R) * (R + 3))
        gamma = mp.sqrt(3) * (R - 1) / (R * (R + 3))
        qp = 2 * R ** mp.mpf("1.5") / (R - 1)
        rp = 1 + mp.sqrt(1 - a**2)
        rm = 1 - mp.sqrt(1 - a**2)
        ctheta = (1 - (a * om) ** 2) ** mp.mpf(".25") / (2 * mp.sqrt(2) * mp.pi ** mp.mpf("1.5"))

        def regularized(v):
            # v=(r-R)/(1+r-R). Split off d log[(r-R)/(1+r-R)].
            d = v / (1 - v)
            r = R + d
            P = r*r + a*a
            q = P * (P * om - a) / ((r - rp) * (r - rm)) + a * (1 - a * om)
            p = om * d * mp.sqrt(r * (r + 2 * R))
            hprime = 1 + 2 / (r - rm) - 2 * rp / ((r - rp) * (r - rm))
            return (gamma * (q / p - hprime) - 1 / (d * (1 + d))) / (1 - v)**2

        # The sqrt double zero makes q/p individually singular. Extra working
        # digits preserve the finite differences at both integration endpoints.
        cut = mp.power(10, -(digits // 2))
        integral = mp.quad(regularized, [cut, mp.mpf(".125"), mp.mpf(".5"), 1 - cut])
        rho = mp.exp(-integral)
        k1 = ctheta / (mp.sqrt(3) * qp)
        k0 = k1 * 3 * R * rho / 2
        dr = 5 * (R - 1)**3 / (48 * R ** mp.mpf("2.5"))
        di = -15 * (R - 1)**4 * (33 - 310 * R + 37 * R**2) / (27648 * mp.sqrt(3) * R**4)
        return dict(R=R, omega=om, gamma=gamma, angular=ctheta, q_peak=qp,
                    rho=rho, R1=k1, R0=k0, ratio=k1/k0, delta_re=dr,
                    delta_im=di, z=k1/dr)


if __name__ == "__main__":
    for spin in (0, .7):
        print("chi", spin)
        for label, value in constants(spin).items():
            print(f"{label:10s} {mp.nstr(value, 20)}")
