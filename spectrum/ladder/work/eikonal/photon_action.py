"""Kerr photon-sphere normal form. All frequencies are M omega.

The principal Hamilton-Jacobi action gives the highest power in N=n+1/2
at each order in 1/L. Inclined orbits hold m/L and the polar action fixed.
"""
from functools import cache
import mpmath as mp
from scipy.optimize import brentq


def equatorial(spin):
    """Closed limiting coefficients for m/L = 1, 0 <= spin < 1."""
    radius = 2 * (1 + mp.cos(2 * mp.acos(-spin) / 3))
    omega = 2 / (mp.sqrt(radius) * (radius + 3))
    gamma = mp.sqrt(3) * (radius - 1) / (radius * (radius + 3))
    b = -5 * (radius - 1)**3 / (96 * radius**mp.mpf("2.5"))
    c = (5 * (radius - 1)**4 * (33 - 310 * radius + 37 * radius**2)
         / (27648 * mp.sqrt(3) * radius**4))
    return radius, omega, gamma, b, c


@cache
def quadrature(order, precision):
    with mp.workdps(precision):
        nodes, weights = mp.gauss_quadrature(order, "legendre")
        return [(mp.sin((node + 1) * mp.pi / 4)**2, weight * mp.pi / 4)
                for node, weight in zip(nodes, weights)]


def inclined(spin, mu, order=32):
    """Evaluate the residue coefficients for 0 <= mu < 1 (prograde or polar).

    X = cos(theta)^2 = X_t sin(v)^2 regularizes the angular turning points.
    All solving/differentiation uses the current mpmath decimal precision.
    """
    if spin == 0:
        return equatorial(spin)
    nodes = quadrature(order, mp.mp.dps)

    def action(carter, omega):
        d = (spin * omega)**2
        if mu == 0:
            return 2 * sum(weight * mp.sqrt(carter + d * y) for y, weight in nodes)
        z = carter + mu**2 - d
        xt = 2 * carter / (z + mp.sqrt(z**2 + 4 * d * carter))
        return 2 * xt * sum(weight * (1 - y) * mp.sqrt(carter / xt + d * xt * y)
                            / (1 - xt * y) for y, weight in nodes)

    target = mp.pi * (1 - mu)

    def polar_polynomial(r):
        return r**2 * (r - 3) + spin**2 * (r + 1)

    def spherical(r):
        impact_m = polar_polynomial(r) / (spin * (1 - r))
        impact_q = r**3 * (4 * spin**2 - r * (r - 3)**2) / (spin * (1 - r))**2
        omega = mu / impact_m
        return omega, impact_q * omega**2

    def mismatch(r):
        omega, carter = spherical(r)
        return action(carter, omega) - target

    re = equatorial(spin)[0]
    rp = brentq(lambda r: float(polar_polynomial(r)), float(re), 3.0)
    if mu == 0:
        radius = mp.findroot(polar_polynomial, (mp.mpf(rp) - .001, mp.mpf(rp) + .001))
        eta = radius**3 * (4 * spin**2 - radius * (radius - 3)**2) / (spin * (1 - radius))**2
        omega = target / action(eta, 1)
        q0 = eta * omega**2
    else:
        margin = (rp - float(re)) * 1.e-9
        seed = brentq(lambda r: float(mismatch(mp.mpf(r))), float(re) + margin, rp - margin)
        radius = mp.findroot(mismatch, (mp.mpf(seed) - margin, mp.mpf(seed) + margin))
        omega, q0 = spherical(radius)
    q = [q0]
    aq = mp.diff(lambda value: action(value, omega), q0)
    for k in (1, 2, 3):
        def previous(x):
            return action(mp.polyval(q[::-1], x), omega + x)

        q.append(-mp.diff(previous, 0, k) / (mp.factorial(k) * aq))

    lam = q0 + (mu - spin * omega)**2
    const = 2 * omega * (spin**2 * omega - spin * mu) - lam + 3 * omega**2 * radius**2

    def delta(r):
        return r**2 - 2 * r + spin**2

    def g(r):
        return mp.sqrt(omega**2 * r * (r + 2 * radius) + const)

    def h(r):
        p = r**2 + spin**2
        return 2 * (p * omega - spin * mu) * p - delta(r) * (q[1] - 2 * spin * (mu - spin * omega))

    def j(r):
        return (r**2 + spin**2)**2 - delta(r) * (q[2] + spin**2)

    def coeff(f, n):
        return mp.diff(f, radius, n) / mp.factorial(n)

    c1 = h(radius) / (2 * g(radius) * delta(radius))
    c2 = (j(radius) / (2 * g(radius) * delta(radius))
          - coeff(lambda r: h(r)**2 / (8 * g(r)**3 * delta(r)), 2))
    c3 = (-q[3] / (2 * g(radius))
          - coeff(lambda r: h(r) * j(r) / (4 * g(r)**3 * delta(r)), 2)
          + coeff(lambda r: h(r)**3 / (16 * g(r)**5 * delta(r)), 4))
    return radius, omega, 1 / c1, c2 / c1**3, (2 * c2**2 - c1 * c3) / c1**5

