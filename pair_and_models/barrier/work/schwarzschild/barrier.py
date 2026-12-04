"""Scalar Schwarzschild quadrupole in units 2M=1; sigma=1/r."""
from dataclasses import dataclass
import numpy as np
from numpy.polynomial import chebyshev as ch
from scipy import linalg, optimize, special
from scipy.fft import dct


GAUNT = 15 / (28 * np.pi)
AMPLITUDE = 0.5
SIGMA_PEAK = 24 / (15 + np.sqrt(417))


def tortoise(z):
    return 1/z + np.log1p(-z) - np.log(z)


X_PEAK = tortoise(SIGMA_PEAK)


def continued_fraction(initial, depth):
    """Horizon expansion in powers of 1-sigma, minimal solution at infinity."""
    def residual(v):
        s = complex(*v)
        den = 0j
        for k in range(depth, -1, -1):
            beta = 2*k*(k-1)+(4+8*s)*k+8*s*s+4*s+7
            den = beta - den
            if k:
                den = k*(k+2*s)**3/den
        return [den.real, den.imag]
    root = optimize.root(residual, [initial.real, initial.imag], tol=2e-13)
    if np.linalg.norm(residual(root.x)) > 2e-11:
        raise RuntimeError(root.message)
    return complex(*root.x)


def to_cheb(values):
    coef = dct(values, type=1) / (len(values)-1)
    coef[[0,-1]] *= 0.5
    return coef


@dataclass
class Mode:
    s: complex
    vec: np.ndarray
    left: np.ndarray
    coef: np.ndarray

    def shape(self, z):
        return ch.chebval(2*z-1, self.coef)

    def deriv(self, z):
        return 2*ch.chebval(2*z-1, ch.chebder(self.coef))


class Barrier:
    def __init__(self, degree=52):
        n = degree
        y = np.cos(np.pi*np.arange(n+1)/n)
        z = self.z = (1+y)/2
        c = (-1.)**np.arange(n+1)
        c[[0,-1]] *= 2
        d = (c[:,None]/c[None,:]) / (y[:,None]-y[None,:]+np.eye(n+1))
        d -= np.diag(d.sum(axis=1))
        self.d = d = 2*d
        self.dd = d @ d
        self.p = z*z*(1-z)
        self.hx = 1-2*z*z
        self.mass = 4*(1+z)
        self.k = (-self.p[:,None]*self.dd
                  -(2*z-3*z*z)[:,None]*d + np.diag(6+z))
        self.c = -2*self.hx[:,None]*d + np.diag(4*z)
        eye = np.eye(n+1)
        self.generator = np.block([[0*eye,eye],
                            [-self.k/self.mass[:,None],-self.c/self.mass[:,None]]])
        ev, vl, vr = linalg.eig(self.generator, left=True, right=True)
        self.modes = []
        for freq in [-.1935-.9673j, -.591-.928j, -1.017-.862j]:
            ix = np.argmin(abs(ev-freq))
            s = ev[ix]
            right = vr[:,ix]/vr[n,ix]       # q at sigma=0 is one
            dual = vl[:,ix].conj()
            dual = dual / (dual @ right)
            self.modes.append(Mode(s, right, dual, to_cheb(right[:n+1])))

    def pencil(self, s):
        return self.k + s*self.c + np.diag(s*s*self.mass)


def coords(x):
    w = special.wrightomega(x-1)
    z = 1/(1+w)
    rho = w/(1+w)                           # stable even near the horizon
    h = x-2*np.log(rho)
    return z, rho, h


def coupling(x):
    arg = (x-X_PEAK)/2
    e = np.exp(-2*np.abs(arg))
    return np.tanh(arg)*4*e/(1+e)**2


def divided_odd(z):
    out = np.zeros_like(z)
    mid = (z>0) & (z<1)
    out[mid] = coupling(tortoise(z[mid]))/(z[mid]**2*(1-z[mid]))
    out[z==1] = -4*np.exp(1-X_PEAK)
    return out


def harmonics(mode, z, p, hx):
    u = AMPLITUDE*mode.shape(z)
    v = mode.s*u
    dx = -p*AMPLITUDE*mode.deriv(z)-hx*v
    # Each complex coefficient contributes it and its conjugate to the real source.
    odd = (3*abs(u)**2*u, u**3)
    derivative = (u*v*dx.conj()+u*v.conj()*dx+u.conj()*v*dx, u*v*dx)
    return odd, derivative
