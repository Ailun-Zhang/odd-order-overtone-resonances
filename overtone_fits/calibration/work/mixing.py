'Spin-weighted spheroidal -> spherical mixing coefficients for s = -2, m = 2 (Kerr modes in h_{l2}).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
from scipy.linalg import eig


def angular_basis(m, size, s=-2):
    lmin = max(abs(m), abs(s))
    ell = np.arange(lmin, lmin + size + 1)
    upper = ell[1:]
    off = np.sqrt((upper ** 2 - m ** 2) * (upper ** 2 - s ** 2) / (4 * upper ** 2 - 1)) / upper
    cosine = np.diag(-m * s / (ell * (ell + 1))) + np.diag(off, 1) + np.diag(off, -1)
    spherical = np.diag(ell[:-1] * (ell[:-1] + 1) - s * (s + 1))
    return ell[:-1], spherical, cosine[:-1, :-1], (cosine @ cosine)[:-1, :-1]


def mixing(l0, m, c, size=24):
    """Spherical components (l = lmin..) of the spheroidal mode connected to l0, normalized to 1 at l0."""
    ell, sph, cos, cos2 = angular_basis(m, size)
    M = sph - 4 * c * cos - c ** 2 * cos2
    vals, vecs = eig(M)
    target = l0 * (l0 + 1) - 2 - 0                      # c = 0 eigenvalue l(l+1) - s(s+1) with s = -2
    k = np.argmin(abs(vals - (target - 4 * c * (-m * (-2) / (l0 * (l0 + 1))))))
    v = vecs[:, k]
    i0 = list(ell).index(l0)
    return dict(zip(ell, v / v[i0]))


if __name__ == "__main__":
    from common import W, CHI
    p = mixing(2, 2, CHI * W[1])
    print("221: l=3/l=2 =", p[3], "(strain fit: 0.06767-0.03210i)")
    for n in range(4):
        print("22%d" % n, {l: np.round(p_, 5) for l, p_ in mixing(2, 2, CHI * W[n]).items() if l <= 4})
