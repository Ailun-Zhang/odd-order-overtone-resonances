"""Causal pair of Letter Eq. (5), in remnant-mass units and exp(-i omega t).

Use B and C for the free target and product exponentials. In the regular
basis the amplitudes are B_d = B+C and K = -i Delta C. Delta = Omega-omega_t
and D = i Delta. The second column approaches t exp(-i omega_t t).
"""
from functools import lru_cache
from pathlib import Path
import numpy as np

@lru_cache(maxsize=1)
def _tracks():
    return np.loadtxt(Path(__file__).with_name("pair_frequencies.csv"), delimiter=",", skiprows=1)

def frequencies(chi):
    """Fundamental and first overtone from componentwise interpolation on the tracked grid."""
    grid = _tracks()
    if not grid[0,0] <= chi <= grid[-1,0]:
        raise ValueError(f"Spin must lie in [{grid[0,0]}, {grid[-1,0]}]")
    # In the sparse, deep throat data the reflection phase winds with log(epsilon).
    # Return the computed roots there, so interpolation cannot invent a coincidence.
    if chi > .99999 and not np.any(grid[:,0]==chi):
        raise ValueError("Beyond spin 0.99999 use a sampled MST spin from pair_frequencies.csv")
    a, b, c, d = (np.interp(chi, grid[:,0], grid[:,j]) for j in range(1,5))
    return complex(a,b), complex(c,d)

def detuning(chi):
    w0, wt = frequencies(chi)
    return 2*w0 - w0.conjugate() - wt

def dress(B, C, delta):
    return B + C, -1j * delta * C

def split(B_d, K, delta):
    if delta == 0:
        raise ValueError("Split amplitudes are singular at exact resonance")
    C = 1j * K / delta
    return B_d - C, C

def regular_basis(time, target, delta):
    """Return u and (u-v)/D at the supplied times; expm1 retains small detunings."""
    t = np.asarray(time, dtype=float)
    u = np.exp(-1j * target * t)
    return u, t*u if delta == 0 else -u*np.expm1(-1j * delta * t)/(1j*delta)

if __name__ == "__main__":
    for spin in (0., .7):
        _, target = frequencies(spin)
        print(f"spin {spin:.1f}   detuning / target linewidth = {abs(detuning(spin)) / -target.imag:.6f}")
