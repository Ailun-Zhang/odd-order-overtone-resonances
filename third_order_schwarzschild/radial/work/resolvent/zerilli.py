"""Hyperboloidal Schwarzschild Regge–Wheeler and Zerilli resolvents, M=1.

The input frequency multiplies t (or tau) as exp(-i omega t). Sigma=2/r
increases from future null infinity to the future horizon. The array grid
includes these endpoints in that order. The source is the already projected,
regular right-hand side of the radial operator pencil. A master-derived strain
correction, when required at nonlinear order, belongs in the observable.
"""

from functools import lru_cache

import mpmath as mp
import numpy as np
from numpy.polynomial import Polynomial as Poly
from numpy.polynomial import chebyshev
from scipy import fft, sparse
from scipy.sparse.linalg import spsolve


def polynomial_coefficients(ell, parity):
    """Return W, Wp, Wp', -4i Wb, -W Vbar, 8i W sigma, 16W(1+sigma)."""
    if int(ell) != ell or ell < 2 or parity not in ("even", "odd"):
        raise ValueError("Choose an integer ell>=2 and parity 'even' or 'odd'")
    sigma = Poly([0, 1])
    p = sigma**2 * (1-sigma)
    if parity == "even":
        lam = (ell-1)*(ell+2)/2
        weight = (1+1.5*sigma/lam)**2
        potential = (2*(lam+1) + 3*sigma + 4.5*sigma**2/lam
                     + 2.25*sigma**3/lam**2)
    else:
        weight = Poly([1])
        potential = ell*(ell+1)-3*sigma
    boost = 1-2*sigma**2
    return (weight, weight*p, weight*p.deriv(), -4j*weight*boost,
            -potential, 8j*weight*sigma, 16*weight*(1+sigma))


def nodal_to_cheb(values):
    values = np.asarray(values, dtype=complex)
    coef = fft.dct(values, type=1)/(len(values)-1)
    coef[[0, -1]] *= .5
    return coef


def cheb_to_nodal(coef):
    data = np.asarray(coef, dtype=complex)*.5
    data[[0, -1]] *= 2
    return fft.dct(data, type=1)


@lru_cache(maxsize=24)
def spectral_matrices(ell, parity, order):
    return matrices_from_polynomials(polynomial_coefficients(ell, parity), order)


def matrices_from_polynomials(terms, order):
    # Keep routes through degrees above N before projecting the final products.
    N = order+1
    size = N+8
    j = np.arange(size, dtype=float)
    identity = sparse.eye(size, format="csc")

    def bands(diags, offsets):
        return sparse.diags(diags, offsets, shape=(size, size), format="csc")

    s0 = bands([np.r_[1., np.full(size-1, .5)], np.full(size-2, -.5)], [0, 2])
    s1 = bands([1/(j+1), -1/(j[2:]+1)], [0, 2])
    convert = s1 @ s0
    # t=1-2sigma, T_n(t) input, Gegenbauer C_n^(2)(t) output.
    first = s1 @ bands([-2*j[1:]], [1])
    second = bands([8*j[2:]], [2])
    sigma = bands([.5*np.ones(size), -(j[:-1]+1)/(4*(j[:-1]+2)),
                   -(j[1:]+3)/(4*(j[1:]+2))], [0, -1, 1])

    def multiply(poly):
        coeff = poly.coef
        matrix = coeff[-1]*identity
        for c in coeff[-2::-1]:
            matrix = sigma @ matrix + c*identity
        return matrix

    _, pp, derivative0, derivative1, constant0, constant1, constant2 = terms
    a0 = multiply(pp) @ second + multiply(derivative0) @ first + multiply(constant0) @ convert
    a1 = multiply(derivative1) @ first + multiply(constant1) @ convert
    a2 = multiply(constant2) @ convert
    return tuple(mat[:N, :N].tocsc() for mat in (a0, a1, a2, convert))


class Resolvent:
    """Outgoing finite section on sigma in [0,1]; ell>=2, either parity."""

    def __init__(self, ell=2, parity="even", order=96):
        self.ell = ell
        self.parity = parity
        self.order = order
        self.a0, self.a1, self.a2, self.convert = spectral_matrices(ell, parity, order)
        self.sigma = .5*(1-np.cos(np.pi*np.arange(order+1)/order))
        self.weight = polynomial_coefficients(ell, parity)[0](self.sigma)

    def operator(self, omega):
        return self.a0 + omega*self.a1 + omega**2*self.a2

    def source_rhs(self, source):
        """Convert a regular source callback S(sigma) or complex Lobatto values."""
        values = source(self.sigma) if callable(source) else np.asarray(source)
        values = np.broadcast_to(values, self.sigma.shape)
        return self.convert @ nodal_to_cheb(self.weight*values)

    def weighted_chebyshev_rhs(self, coefficients):
        """W*S coefficients in T_k(1-2 sigma), with any verified zero tail omitted."""
        coef = np.asarray(coefficients, dtype=complex)
        if coef.ndim != 1 or len(coef) > self.order+1:
            raise ValueError("Provide a vector through at most the solver's radial order")
        return self.convert @ np.pad(coef, (0, self.order+1-len(coef)))

    def polynomial_rhs(self, weighted_polynomial):
        """Prepare an exactly known W*S power polynomial without sampling noise."""
        transform = Poly([.5, -.5])
        coef = chebyshev.poly2cheb(weighted_polynomial(transform).coef)
        return self.weighted_chebyshev_rhs(coef)

    def solve_coefficients(self, omega, rhs):
        """Solve with a prepared right-hand side and return field Cheb coefficients."""
        return spsolve(self.operator(omega), rhs)

    def solve(self, omega, source):
        return cheb_to_nodal(self.solve_coefficients(omega, self.source_rhs(source)))

    def outgoing(self, omega, rhs):
        """Master coefficient u(sigma=0) from a previously prepared, frozen RHS."""
        return np.sum(self.solve_coefficients(omega, rhs))

    def mode_coefficients(self, omega):
        """Regular normalized homogeneous field at a known isolated QNM."""
        A = self.operator(omega)
        tail = spsolve(A[1:, 1:], -A[1:, 0].toarray().ravel())
        u = np.r_[1., tail]
        return u/np.sum(u)

    def _schur(self, omega):
        A = self.operator(omega)
        lower = A[1:, 1:]
        u = np.r_[1., spsolve(lower, -A[1:, 0].toarray().ravel())]
        derivative_u = (self.a1+2*omega*self.a2) @ u
        dsmall = derivative_u[0]-(A[0, 1:] @ spsolve(lower, derivative_u[1:]))[0]
        return (A[0, :] @ u)[0], dsmall

    def spectral_pole(self, guess):
        omega = complex(guess)
        for _ in range(12):
            value, derivative = self._schur(omega)
            correction = value/derivative
            omega -= correction
            if abs(correction) < 2e-14:
                return omega
        if abs(correction) > 1e-10:
            raise ArithmeticError("Spectral QNM iteration failed")
        return omega

    def algebraic_residue(self, omega, rhs):
        """Laurent projection E v (w^T f)/(w^T A' v) by a Schur complement."""
        A = self.operator(omega)
        lower = A[1:, 1:]
        u = np.r_[1., spsolve(lower, -A[1:, 0].toarray().ravel())]
        adjoint = np.r_[1., spsolve(lower.T.tocsc(), -A[0, 1:].toarray().ravel())]
        return np.sum(u)*(adjoint @ rhs)/(adjoint @ ((self.a1+2*omega*self.a2) @ u))


def manufactured_source(ell, parity, omega, field):
    """Return W L(omega) field for a specified ordinary sigma polynomial."""
    _, pp, d0, d1, c0, c1, c2 = polynomial_coefficients(ell, parity)
    return (pp*field.deriv(2) + (d0+omega*d1)*field.deriv()
            + (c0+omega*c1+omega**2*c2)*field)


def axial_fraction(omega, ell, depth, inversion=0):
    """Horizon-series Regge–Wheeler continued fraction; mpmath arithmetic."""
    sw = 4*mp.j*omega
    def a(n):
        return (n+1)*(n+1-sw)
    def b(n):
        return -2*n*(n+1)+4*sw*n+2*sw-2*sw**2-ell*(ell+1)+3
    def c(n):
        return (n-sw)**2-4
    ratio = mp.mpc(0)
    for j in range(depth, inversion, -1):
        ratio = -c(j)/(b(j)+a(j)*ratio)
    left = mp.mpc(0)
    for j in range(inversion):
        left = -a(j)/(b(j)+c(j)*left)
    return b(inversion)+c(inversion)*left+a(inversion)*ratio


def axial_pole(ell, n, guess, depth=400, dps=36):
    with mp.workdps(dps):
        return mp.findroot(lambda w: axial_fraction(w, ell, depth, n),
                           (mp.mpc(guess), mp.mpc(guess)+mp.mpf(".00001")),
                           tol=mp.power(10, -(dps-6)))
