"""Multiprecision Leaver radial and spin-weighted angular roots for l=m, n=0,1.

python -B work/zdm/leaver_mp.py
Optional extra spins may be supplied as decimal arguments. The standard set
checks each pole with two independent angular/radial cutoffs and precisions.
The double-precision roots seed the arbitrary-precision equations.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
import sys
from functools import lru_cache
from pathlib import Path

sys.dont_write_bytecode = True
from mpmath import mp

from matched import cubic, shifts
from ringdown import angular_eigenvalue, frequency

DEFAULT = ['0.99', '0.995', '0.998', '0.999', '0.9995', '0.9999', '0.99995', '0.99999']
DATA = Path(__file__).resolve().parents[2] / 'data'


@lru_cache(maxsize=32)
def angular_bands(m, size, digits):
    """Matrix elements of cos(theta) and of its square before truncation."""
    s = -2
    diag = [mp.mpf(-m*s)/(j*(j+1)) for j in range(m, m+size+1)]
    off = [mp.sqrt(mp.mpf((j*j-m*m)*(j*j-s*s))/(4*j*j-1))/j
           for j in range(m+1, m+size+1)]
    square_diag = [diag[j]**2 + off[j]**2 + (off[j-1]**2 if j else 0)
                   for j in range(size)]
    square_off = [off[j]*(diag[j]+diag[j+1]) for j in range(size-1)]
    square_two = [off[j]*off[j+1] for j in range(size-2)]
    spherical = [(m+j)*(m+j+1)-s*(s+1) for j in range(size)]
    return spherical, diag[:size], off[:size-1], square_diag, square_off, square_two


def angular(c, m=2, size=20):
    spherical, diag, off, square_diag, square_off, two = angular_bands(m, size, mp.dps)
    linear, quadratic = -4*c, -c*c
    main = [j + linear*x + quadratic*y for j,x,y in zip(spherical,diag,square_diag)]
    first = [linear*x + quadratic*y for x,y in zip(off,square_off)]
    second = [quadratic*x for x in two]
    def schur(value):
        d = [entry-value for entry in main]
        e = first.copy()
        for k in range(size-1, 1, -1):
            sub, sub2 = e[k-1], second[k-2]
            d[k-1] -= sub**2/d[k]
            e[k-2] -= sub*sub2/d[k]
            d[k-2] -= sub2**2/d[k]
        return d[0] - e[0]**2/d[1]
    seed = mp.mpc(angular_eigenvalue(m, complex(c), min(16,size)))
    return mp.findroot(schur, (seed, seed+mp.mpf('1e-8')))


def radial(omega, spin, n, m, depth, angular_size):
    s = -2
    gap = mp.sqrt((1-spin)*(1+spin))
    xi = -s - mp.j * (2*omega*(1+gap) - m*spin)/(2*gap)
    eta = -mp.j * (2*omega*(1-gap) - m*spin)/(2*gap)
    p = mp.j * omega * gap
    alpha = 1 + 2*s + xi + eta - 2*mp.j*omega
    gamma, delta = 1+s+2*eta, 1+s+2*xi
    mean = (gamma+delta)/2
    sigma = (angular(spin*omega,m,angular_size) + (spin**2-8)*omega**2
             + p*(2*alpha+gamma-delta) + (1+s-mean)*(s+mean))
    db = 4*p - 2*alpha + gamma-delta
    b0 = alpha*(4*p-delta)-sigma
    upper = lambda j: (j+1)*(j+delta)
    center = lambda j: j*(-2*j+db)+b0
    lower = lambda j: (j+alpha-1)*(j+alpha-gamma)
    # Backward substitution for c_j/c_{j-1}. Seed c_(N+1)/c_N=1.
    right = 1
    for j in range(depth, n, -1):
        right = -lower(j)/(center(j)+upper(j)*right)
    left = 0
    for j in range(n):
        left = -upper(j)/(center(j)+lower(j)*left)
    return center(n)+lower(n)*left+upper(n)*right


def mp_root(spin, n, seed, depth, size):
    # The root is simple. A local finite-difference slope near the
    # double-precision seed gives a fixed chord step for the mp refinement.
    gap = mp.sqrt((1-spin)*(1+spin))
    do = gap * mp.mpf('0.000001')
    def f(w):
        return radial(w,spin,n,2,depth,size)
    w = mp.mpc(seed)
    y = f(w)
    slope = (f(w+do)-y)/do
    for _ in range(5):
        new = w-y/slope
        val = f(new)
        if abs(val) < mp.mpf('1e-26'):
            return new, abs(val)
        slope = (val-y)/(new-w)
        w, y = new, val
    raise ArithmeticError((spin,n,abs(y)))


def compute(spin_s):
    mp.dps = 45
    spin = mp.mpf(spin_s)
    eps = mp.sqrt((1-spin)*(1+spin))
    q = mp.sqrt((1-spin)/2)
    delt = mp.sqrt(7-mp.mpf('2.25')-angular(mp.mpf(1)).real)
    first, full = shifts(spin, delt)
    w, coarse, residuals = [], [], []
    depth1 = max(440, int(mp.ceil(36/eps)))
    depth2 = max(950, int(mp.ceil(85/eps)))
    for n in (0,1):
        mp.dps = 35
        guess = 1 - q*(delt+mp.j*(n+mp.mpf('0.5'))-full[n])
        seed = frequency(float(spin),2,n,complex(guess),depth1,16)
        wa, _ = mp_root(spin,n,seed,depth1,16)
        mp.dps = 45
        wb, rb = mp_root(spin,n,wa,depth2,22)
        w.append(wb)
        coarse.append(wa)
        residuals.append(rb)
    assert mp.mpf('2.8') < w[1].imag/w[0].imag < mp.mpf('3.2')
    D = cubic(w)
    Dma, Dlin = q*cubic(full), q*cubic(first)
    diff = max(abs(a-b) for a,b in zip(w,coarse))
    assert diff < mp.mpf('3e-10')*eps
    fmt = lambda a: mp.nstr(a,26)
    row = [spin_s,fmt(eps),fmt(q),fmt(delt),depth1,depth2,fmt(diff),fmt(max(residuals))]
    row += [fmt(c) for z in w for c in (z.real,z.imag)]
    for z in (D, Dma, Dlin):
        row.extend((fmt(z.real),fmt(z.imag),fmt(abs(z)/-w[1].imag)))
    row.extend((fmt(((D-Dma)/eps**3).real),fmt(((D-Dma)/eps**3).imag)))
    return row


if __name__ == '__main__':
    args = sys.argv[1:]
    outfile = DATA / ('zdm_leaver_extra.csv' if args else 'zdm_leaver.csv')
    fields = ['chi','epsilon','sqrt_one_minus_chi_over_two','extremal_delta','depth_35dps',
              'depth_45dps','max_pole_refinement','max_absolute_recurrence_residual',
              'w0_re','w0_im','w1_re','w1_im','detuning_re','detuning_im','relative',
              'matched_re','matched_im','matched_relative','linear_shift_re','linear_shift_im',
              'linear_shift_relative','remainder_over_eps3_re','remainder_over_eps3_im']
    with outfile.open('w',newline='',encoding='utf-8') as f:
        out = csv.writer(f)
        out.writerow(fields)
        for arg in args or DEFAULT:
            row = compute(arg)
            out.writerow(row)
            f.flush()
            print(arg, 'relative',row[14], 'matched',row[17], 'refinement',row[6], flush=True)


