'Published regulated source reduction from radial. Only local coefficient generation is required.'
import re,json
from pathlib import Path
import numpy as np
from numpy.polynomial import polynomial as P
from scipy.signal import lfilter
DATA=Path(__file__).resolve().parents[2]/"data"
X=np.array([1.,-1.])
G=np.array([0.,.5,-1.,.5])
BETA=np.array([-1.,4.,-2.])


def wolfram_float(s):
    return float(re.sub(r"\x60[0-9.]*", "", s).replace("*^", "e"))


def complex_pair(pair):
    return complex(*(wolfram_float(s) for s in pair))


def cross_source_series(ell,parent,other):
    """Combine the four rational terms before removing their cancelling endpoint poles."""
    n = len(parent) - 6
    cfg = json.loads((DATA / f"cubic_td_cross_{ell}{ell}.json").read_text())
    terms = np.zeros(n+1, complex)
    lost_horizon = np.zeros(2, complex)
    for c, v, w in zip(cfg['coeffs'],
                       [parent, parent, P.polyder(parent), P.polyder(parent)],
                       [other, P.polyder(other), other, P.polyder(other)]):
        num = np.array([complex_pair(z) for z in c['num']])
        den = np.array([complex_pair(z) for z in c['den']])
        scale = np.max(abs(den))
        num, den = num/scale, den/scale
        horizon_order = np.flatnonzero(den != 0)[0]
        den = den[horizon_order:]
        scri_order = (3 if '(-1 + y)^3' in c['poles'] else
                      1 if '(-1 + y)' in c['poles'] else 0)
        smooth, rem = P.polydiv(den, P.polypow(X, scri_order))
        if np.max(abs(rem)) > 1e-12:
            raise ArithmeticError("scri pole removal lost precision")
        weights = np.trim_zeros(smooth, 'b')
        numerator = P.polymul(num, P.polypow(X, 3 - scri_order))
        combined = np.convolve(v, w)[:n+3]
        coeff = lfilter(numerator, weights, combined)
        if horizon_order:
            lost_horizon[2-horizon_order:] += coeff[:horizon_order]
        terms += coeff[horizon_order:horizon_order+n+1]
    # All three inverse factors 1/(1-y) can be undone by tail summation
    # because the fully assembled numerator has a third-order zero at scri.
    scri_defects = []
    for _ in range(3):
        scri_defects.append(abs(sum(terms)))
        terms = -np.r_[np.cumsum(terms[:0:-1])[::-1], 0.0]
    return terms, cfg, np.max(abs(lost_horizon)), max(scri_defects)


def radial_coefficients(ell, omega):
    """Polynomial coefficients A U''+B U'+C U = D F, prime = d/dy."""
    lam = (ell-1)*(ell+2)/2
    if ell % 2:
        den = np.array([1.])
        pot = P.polyadd(ell*(ell+1)/2, -1.5*X)
    else:
        den = P.polypow(P.polyadd(lam, 1.5*X), 2)
        coeffs = [lam**2*(lam+1), 1.5*lam**2, 2.25*lam, 9/8]
        pot = P.Polynomial(coeffs)(P.Polynomial(X)).coef
    a = P.polymul(den, G)
    b = P.polymul(den, P.polyadd(P.polyder(G), 2j*omega*BETA))
    c = P.polysub(P.polymul(den, P.polyadd(4j*omega*X, 8*omega**2*P.polyadd(1,X))), pot)
    return a,b,c,den

