'Regular gravitational forcing for a mode-pure evolved Schwarzschild parent.'
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial import polynomial as pol
from scipy.signal import lfilter

from evolution_td import W220, parent_coefficients


DATA = Path(__file__).resolve().parent.parent / "data"
CHANNELS = ((4, 4), (2, 0), (3, 0), (4, 0))


def number(pair):
    return complex(*(float(re.sub(r"`[0-9.]*", "", z).replace("*^", "e")) for z in pair))


def driving_frequency(m):
    return 2 * W220 if m else W220 - W220.conjugate()


@lru_cache(maxsize=16)
def source_coefficients(ell, m, depth=1200):
    """Return the regular divided source in powers of y=1-2/r and TT factors.

    Combine the four bilinears before cancelling endpoint poles. Division by
    (1-y) with a vanishing sum uses reverse tail summation, avoiding direct
    subtraction of individually large, singular terms. Source terms use
    d/dy of the factored physical QNM, and unit outgoing Zerilli parents.
    """
    if (ell, m) not in CHANNELS:
        raise ValueError("No regulated source supplied for this channel")
    cfg = json.loads((DATA / f"quad_td_source_{ell}{m}.json").read_text())
    parent = parent_coefficients(depth+12)
    other = parent if m else parent.conj()
    left = parent, parent, pol.polyder(parent), pol.polyder(parent)
    right = other, pol.polyder(other), other, pol.polyder(other)
    total = np.zeros(depth+1, complex)
    horizon_cancellation = np.zeros(2, complex)
    x = np.array([1., -1.])
    for term, v, w in zip(cfg["coeffs"], left, right):
        num = np.array([number(z) for z in term["num"]])
        den = np.array([number(z) for z in term["den"]])
        size = np.max(abs(den))
        num, den = num/size, den/size
        kh = np.flatnonzero(den != 0)[0]
        ki = 3 if "(-1 + y)^3" in term["poles"] else int("(-1 + y)" in term["poles"])
        smooth, rem = pol.polydiv(den[kh:], pol.polypow(x, ki))
        if np.max(abs(rem)) > 1e-12:
            raise ArithmeticError("Source endpoint cancellation failed")
        numer = pol.polymul(num, pol.polypow(x, 3-ki))
        series = lfilter(numer, np.trim_zeros(smooth, "b"),
                         np.convolve(v, w)[:depth+3])
        if kh:
            horizon_cancellation[2-kh:] += series[:kh]
        total += series[kh:kh+len(total)]
    defects = [np.max(abs(horizon_cancellation))]
    for _ in range(3):
        defects.append(abs(total.sum()))
        total = -np.r_[np.cumsum(total[:0:-1])[::-1], 0.]
    # The compact sigma PDE is twice the compact y-series radial equation.
    return 2*total, number(cfg["tt0"]), number(cfg["tt1"]), max(defects)


def rhs_and_observable(ell, m, sigma, depth=1200):
    """Return (R_sigma, tt0, tt1). A unit-strain pair gives physical V/6.

    If raw regular master V is evolved with R_sigma exp(-i Omega tau), the
    normalized Bondi-strain ratio is tt0 exp(-i Omega tau) + tt1 V_scri(tau).
    """
    series, tt0, tt1, _ = source_coefficients(ell, m, depth)
    return pol.polyval(1-np.asarray(sigma), series), tt0, tt1
