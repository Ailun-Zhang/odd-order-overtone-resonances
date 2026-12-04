"""Independent spin-weighted spherical spectral representation of the angular ODE."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from functools import lru_cache
from pathlib import Path
import csv

import numpy as np
from scipy.linalg import eigvals, eigh

S = -2
ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=None)
def operators(m, upper):
    ell = np.arange(max(abs(S), abs(m)), upper + 1)
    def neighbor(j):
        return np.sqrt((j*j-m*m)*(j*j-S*S)) / (j*np.sqrt(4*j*j-1))
    x = np.diag(-m*S / (ell*(ell + 1)))
    side = neighbor(ell[1:])
    x += np.diag(side, 1) + np.diag(side, -1)
    x2 = x@x
    x2[-1, -1] += neighbor(upper + 1)**2
    return np.diag(ell*(ell+1) - S*(S+1)), x, x2


def angular(ell, m, c, upper=24):
    diagonal, x, x2 = operators(m, upper)
    h = diagonal + (2*c*S)*x - (c*c)*x2
    rank = ell - max(abs(m), abs(S))
    if np.imag(c) == 0:
        return eigh(h.real, eigvals_only=True, subset_by_index=[rank,rank])[0]
    vals = eigvals(h, check_finite=False)
    return vals[np.argsort(vals.real)[rank]]


def delta_value(ell, m, upper=24):
    A = angular(ell, m, m/2, upper)
    return A, np.sqrt(complex(7*m*m/4-(S+0.5)**2-A))


if __name__ == '__main__':
    with (ROOT/'data/extremal_angular.csv').open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['l','m','c','A','delta_re','delta_im','A_abs_diff_L16_L24'])
        for ell in range(2,7):
            for m in range(ell+1):
                A, d = delta_value(ell,m)
                out.writerow([ell,m,m/2,f'{A:.15g}',f'{d.real:.15g}',f'{d.imag:.15g}',f'{abs(A-angular(ell,m,m/2,16)):.4g}'])
