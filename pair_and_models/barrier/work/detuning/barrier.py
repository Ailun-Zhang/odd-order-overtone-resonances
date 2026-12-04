"""Legendre Galerkin evolution and independent outgoing Frobenius shooting."""
from math import comb
import numpy as np
from numpy.polynomial import legendre as leg
from scipy.linalg import eig
from scipy.optimize import root

R = 2.1
V0 = R**2 + 0.25

def select_degrees(coeff, degrees):
    padded = np.pad(coeff, (0, max(0, degrees[-1] + 1 - len(coeff))))
    return padded[degrees]

def evolution_matrix(eta, max_degree, parity):
    degrees = np.arange(parity, max_degree + 1, 2)
    count = len(degrees)
    # (1-y^2) P_n'' - 2y P_n' = -n(n+1) P_n
    stiff = np.diag(-(degrees * (degrees + 1) + V0))
    damp = -np.eye(count)
    y6 = leg.poly2leg([0.] * 6 + [1.])
    for j, n in enumerate(degrees):
        mode = np.zeros(n + 1)
        mode[-1] = 1
        stiff[:, j] -= eta * select_degrees(leg.legmul(mode, y6), degrees)
        if n:
            damp[:, j] -= 2 * select_degrees(leg.legmulx(leg.legder(mode)), degrees)
    op = np.block([[np.zeros_like(stiff), np.eye(count)], [stiff, damp]])
    return op, degrees

def modes(eta, degree, parity):
    op, degrees = evolution_matrix(eta, degree, parity)
    lam, left, right = eig(op, left=True)
    mask = np.where(lam.imag < -0.1)[0]
    selected = mask[np.argsort(lam[mask].real)[::-1]]
    return op, degrees, lam, left, right, selected

def mode_data(system, n):
    _, degrees, lam, _, right, idx = system
    j = idx[n // 2]
    m = len(degrees)
    profile = right[:m, j] / np.sum(right[:m, j])
    return 1j * lam[j], profile

def detuning(eta, degree):
    w0 = mode_data(modes(eta, degree, 0), 0)[0]
    w1 = mode_data(modes(eta, degree, 1), 1)[0]
    delta = 2 * w0 - w0.conjugate() - w1
    return abs(delta) / (-w1.imag), delta, w0, w1

def frobenius_condition(w, eta, parity, terms=90):
    # q=sum a_k z^k, z=1-y. The outgoing solution has a_0=1.
    s = -1j * w
    a = np.zeros(terms + 1, complex)
    a[0] = 1.
    c = s * (s + 1) + V0
    weights = [(-1)**j * comb(6, j) for j in range(7)]
    for k in range(terms):
        potential = sum(weights[j] * a[k - j] for j in range(min(k, 6) + 1))
        num = (k * (k - 1) + 2 * k * (1 + s) + c) * a[k] + eta * potential
        a[k + 1] = num / (2 * (k + 1) * (k + 1 + s))
    return np.sum(a) if parity else np.arange(len(a)) @ a

def frobenius_root(guess, eta, parity, terms=90):
    def condition(w):
        z = frobenius_condition(complex(*w), eta, parity, terms)
        return [z.real, z.imag]
    fit = root(condition, [guess.real, guess.imag], tol=1e-12)
    w = complex(*fit.x)
    if abs(frobenius_condition(w, eta, parity, terms)) > 3e-13:
        raise RuntimeError(f"Frobenius shooting residual {fit.fun}")
    return w
