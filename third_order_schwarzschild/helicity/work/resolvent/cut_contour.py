"""Exterior complex scaling of the regular RWZ equation on the imaginary cut.

Contour: r=2+2*a*(1-t)/t from scri t=0 to the horizon t=1. With a pointing
into the upper/lower left quadrant an incoming homogeneous term grows at the
outer endpoint for omega=-i gamma. This imposes the respective outgoing lip.
"""

import numpy as np
from numpy.polynomial import Polynomial as Poly

from zerilli import Resolvent, matrices_from_polynomials


def contour_coefficients(ell, parity, a):
    """Weighted polynomial multipliers in the computational coordinate t."""
    t = Poly([0, 1])
    d = a+(1-a)*t
    if parity == "even":
        lam = (ell-1)*(ell+2)/2
        dw = (d+1.5*t/lam)**2
        potential = (2*(lam+1)*d**3+3*t*d**2+4.5*t**2*d/lam
                     +2.25*t**3/lam**2)
    elif parity == "odd":
        dw = Poly([1])
        potential = ell*(ell+1)*d-3*t
    else:
        raise ValueError("Choose 'even' or 'odd'")
    weight = d*dw
    pp = t**2*(1-t)*d/a
    fp = (2*t*d-3*t**2+2*(1-a)*t**2*(1-t))/a
    drift = -4j*(d**2-2*t**2)/a
    return weight, weight*pp, weight*fp, weight*drift, -potential, 8j*t*dw, 16*(d+t)*dw


class ContourResolvent(Resolvent):
    """Operators are built in t, while source callbacks receive physical sigma=2/r."""

    def __init__(self, ell, parity, order, a):
        self.ell, self.parity, self.order, self.a = ell, parity, order, a
        terms = contour_coefficients(ell, parity, a)
        self.a0, self.a1, self.a2, self.convert = matrices_from_polynomials(terms, order)
        self.t = .5*(1-np.cos(np.pi*np.arange(order+1)/order))
        self.sigma = self.t/(a+(1-a)*self.t)
        self.weight = terms[0](self.t)
