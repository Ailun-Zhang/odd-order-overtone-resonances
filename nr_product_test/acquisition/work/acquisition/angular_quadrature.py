"""Band-limited equiangular spin-weighted transforms for the scri frame calculation.

Windows wheels for spinsfast are unavailable. Use the same theta=0..pi and
phi=2*pi*j/nphi grid, spherical Wigner harmonics, Fourier azimuth sum and
Clenshaw-Curtis integration in cos(theta). Positive/negative m remain separate.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from functools import lru_cache

import numpy as np
import quaternionic
import spherical


@lru_cache(maxsize=256)
def matrices(spin, lmax, ntheta):
    theta = np.linspace(0., np.pi, ntheta)
    rotors = quaternionic.array.from_spherical_coordinates(theta, np.zeros(ntheta))
    harmonics = spherical.Wigner(lmax).sYlm(spin, rotors)
    orders = np.arange(ntheta)
    moments = np.zeros(ntheta)
    moments[::2] = 2 / (1 - orders[::2]**2)
    cheb = np.polynomial.chebyshev.chebvander(np.cos(theta), ntheta-1)
    weights = np.linalg.solve(cheb.T, moments)
    modes = {}
    for m in range(-lmax, lmax+1):
        l = np.arange(max(abs(m), abs(spin)),lmax+1)
        inds = l*(l+1)+m
        Y = np.ascontiguousarray(harmonics[:, inds])
        modes[m] = inds, Y.T, np.ascontiguousarray(2*np.pi*weights[:,None]*Y.conjugate())
    return modes


def salm2map(salm, s, lmax, Ntheta, Nphi):
    a = np.asarray(salm, dtype=complex)
    fourier = np.zeros((*a.shape[:-1], Ntheta, Nphi), dtype=complex)
    for m, (ix, transpose, _) in matrices(s,lmax,Ntheta).items():
        fourier[...,m % Nphi] = a[...,ix] @ transpose
    return np.fft.ifft(fourier,axis=-1)*Nphi


def map2salm(map, s, lmax):
    g = np.asarray(map, dtype=complex)
    ntheta, nphi = g.shape[-2:]
    fourier = np.fft.fft(g,axis=-1)/nphi
    a = np.zeros((*g.shape[:-2],(lmax+1)**2), dtype=complex)
    for m, (ix, _, project) in matrices(s,lmax,ntheta).items():
        a[...,ix] = fourier[...,m % nphi] @ project
    return a

