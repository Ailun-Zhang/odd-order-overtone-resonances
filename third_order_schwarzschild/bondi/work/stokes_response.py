"""Propagate the half-jump of a neutral quadratic RWZ master into Bondi strain.

The difference of two horizon-regular lateral solutions has zero quadratic
forcing. Its interaction with the 220 parent is therefore a bilinear vacuum
Einstein calculation. Only the input half-difference, the physical cubic
frequency, and the final Bondi frame enter. Indices in ORDERS2 just count the
two fields in this auxiliary bilinear problem.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import argparse
import csv
import os
import sys
from functools import lru_cache

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from numpy.polynomial import Polynomial, polynomial as poly

from coupled_metric import DATA, DRIVE, HERE, NU, OMEGA, metric_fields
from phase_source import first_metric, fourier_mode, projections, ring
from curvature import ZERO, einstein
from projections import background, master_source, quadrature, sphere
from bondi import LaurentSphere, first
from frozen_source import apply_pencil
sys.path.insert(0, str(HERE / "resolvent"))
from multidomain import MultiDomain

ORDERS2 = (ZERO, (1, 0), (0, 1), (1, 1))
RATE = -1j * DRIVE
NEUTRAL_RATE = -1j * NU


@lru_cache(None)
def half_jump(ell):
    """Upper-r lip minus median in raw master units for unit parent strain.

    The recurrence file's 'minus' label is upper-r, checked against the
    independently rotated-contour endpoints in radial.
    """
    with np.load(DATA / f"quadratic_master_{ell}0.npz") as d:
        interior = (d["minus"] - d["plus"]) / 12
    with (DATA / "quadratic_convergence.csv").open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["l"]) == ell and int(r["m"]) == 0]
    r = max(rows, key=lambda row: int(row["N"]))
    outer = (complex(float(r["minus_re"]), float(r["minus_im"])) -
             complex(float(r["plus_re"]), float(r["plus_im"]))) / 12
    return interior, outer


def compact_source(grid, ells, angular):
    u, wt = quadrature(angular)
    r = grid.r
    jets = None
    for ell in ells:
        series, _ = half_jump(ell)
        radius = np.max(abs(grid.y))
        n = min(len(series), max(5, int(np.ceil(-49 / np.log(radius)))))
        z = poly.polyval(grid.y, series[:n])
        dz = grid.yp * poly.polyval(grid.y, poly.polyder(series[:n])) + 1j * NU * grid.hp * z
        vals = metric_fields(grid, (ell, 0), dict(Qtt=0, Qtr=0, Qsharp=0, Pt=0, Pr=0), z, dz)
        radial = []
        for v in vals:
            dv = grid.dr(NU, v)
            radial.append((v, dv, grid.dr(NU, dv)))
        h = fourier_mode(ell, 0, NU, np.asarray(radial), u)
        jets = h if jets is None else tuple(a + b for a, b in zip(jets, h))

    g = {ZERO: background(np.repeat(r, len(u)), np.tile(u, len(r))),
         (1, 0): first_metric(grid, u, 1), (0, 1): jets}
    tensor = -einstein(g, ORDERS2)[1, 1]
    q = projections(r, u, wt, tensor, 2, 2)
    dq = {key: grid.dr(DRIVE, v) for key, v in q.items()}
    return r * r * master_source(r, 2, DRIVE, q, dq)[0]


def outgoing_neutral(space, ell):
    """Retarded homogeneous expansion at scri, including the correct lip amplitude."""
    lam = ell * (ell + 1)
    n = (lam - 2) / 2
    x = Polynomial([0, 1])
    f = 1 - 2*x
    if ell % 2:
        den, num = Polynomial([1]), f * (lam*x**2 - 6*x**3)
    else:
        den = (n + 3*x)**2
        num = 2*f*x**2*(n*n*(n+1) + 3*n*n*x + 9*n*x**2 + 9*x**3)
    def star(p):
        return -x*x*f*p.deriv()
    a = [half_jump(ell)[1]]
    for j in range(1, space.second_degree + 1):
        p = Polynomial(a)
        res = den * (star(star(p)) - 2*NEUTRAL_RATE*star(p)) - num*p
        a.append(-res.coef[j+1] / (2 * NEUTRAL_RATE * j * den.coef[0]))
    return poly.polyval(space.x, a)


def retarded_metric(s, ell):
    p = outgoing_neutral(s, ell)
    r, f = s.r, s.f
    lam = ell * (ell + 1)
    mu = lam - 2
    n = mu / 2
    cap = mu + 6/r
    time_radial = lambda a: s.dr(a) - NEUTRAL_RATE*a/f
    h = np.zeros_like(s.g0())
    harmonics = sphere(ell, 0)(s.u)
    if ell % 2:
        curl = mu*p/(2*r)
        ht = f*r*r/mu*(time_radial(curl)+2*curl/r)
        hr = r*r*NEUTRAL_RATE*curl/(f*mu)
        for a, v in enumerate(harmonics[3:5], 2):
            h[:, :, 0, a] = h[:, :, a, 0] = ht[:, None]*v
            h[:, :, 1, a] = h[:, :, a, 1] = (hr + ht/f)[:, None]*v
    else:
        y = harmonics[0]
        k = f*time_radial(p) + (n*(n+1)*r*r+3*n*r+6)*p / (r*r*(n*r+3))
        hrr = r*time_radial(k)/f + cap*(lam*p/(2*r)-k)/(2*f*f)
        htr = NEUTRAL_RATE*(r*k-cap*p/2)/f
        htt = f*f*hrr
        h[:, :, 0, 0] = htt[:, None]*y
        h[:, :, 0, 1] = h[:, :, 1, 0] = (htr + htt/f)[:, None]*y
        h[:, :, 1, 1] = (hrr + 2*htr/f + htt/f**2)[:, None]*y
        h[:, :, 2:, 2:] = (r*r*k)[:, None, None, None]*y[None, :, None, None]*s.omega
    return h


def counter(sig, c):
    return sum(apply_pencil(sig, cc*(2/sig)**j, -j*cc*(2/sig)**j/sig,
                            j*(j+1)*cc*(2/sig)**j/sig**2) for j, cc in c.items())


def boundary_data(ells, rho=.022, angular=15):
    s = LaurentSphere(rho, 56, angular, 19, 16)
    _, h, xi, b = first(s)
    hz = sum(retarded_metric(s, ell) for ell in ells)
    xz, bz = s.to_bondi(hz, NEUTRAL_RATE, 0)
    k = -1j*OMEGA
    induced = -s.lie(xi, k, 2, hz, NEUTRAL_RATE, 0) - s.lie(xz, NEUTRAL_RATE, 0, b, k, 2)
    phase = s.f**(-4*RATE)
    shift = s.master(induced, RATE, 2, 2) * phase
    c = {j: s.coeff(shift, -j) for j in range(4)}
    ca = s.coeff(b[:, :, 2:, 2:], -1)
    cb = s.coeff(bz[:, :, 2:, 2:], -1)
    prod = 2*s.projected_tensor_product(ca[None], cb[None], 2, 2)[0]
    contact = (k*NEUTRAL_RATE/RATE - RATE)*prod/24
    jets = {}
    for ij, met, rate, m in [(ZERO, s.g0(), 0, 0), ((1, 0), h, k, 2),
                             ((0, 1), hz, NEUTRAL_RATE, 0)]:
        d = s.deriv(met, rate, m)
        dd = s.deriv(d, rate, m)
        jets[ij] = tuple(a.reshape((-1,)+a.shape[2:]) for a in (met, d, dd))
    tensor = -einstein(jets, ORDERS2)[1, 1].reshape((s.n, len(s.u), 4, 4))
    f = s.f[:, None]
    t = tensor.copy()
    t[:, :, 1, 1] = tensor[:, :, 1, 1] - 2*tensor[:, :, 0, 1]/f + tensor[:, :, 0, 0]/f**2
    t[:, :, 0, 1] = t[:, :, 1, 0] = tensor[:, :, 0, 1] - tensor[:, :, 0, 0]/f
    t[:, :, 1, 2:] = t[:, :, 2:, 1] = tensor[:, :, 1, 2:] - tensor[:, :, 0, 2:]/f[:, :, None]
    q = projections(s.r, s.u, s.w, t, 2, 2)
    dq = {key: s.dr(v)-RATE*v/s.f for key, v in q.items()}
    reg = s.r**2*phase*master_source(s.r, 2, DRIVE, q, dq)[0] + counter(2*s.x, c)
    coeffs = [s.coeff(reg, i)/2**i for i in range(11)]
    residue = max(abs(s.coeff(reg, i)) for i in range(-4, 0))
    return c, contact, coeffs, residue


def solve(ells, angle, degree, cut, ang, interior_pts):
    c, contact, endpoint, residual = boundary_data(ells, rho=.022 if degree < 17 else .019)
    nodes = MultiDomain(2, "even", angle, degree, boundaries=(0, .025, .060, .15, .35, .65, .86, 1))
    circ = ring(0, .23, 76)
    hs = compact_source(circ, ells, ang) + counter(1-circ.y, c)
    hc = np.fft.fft(hs)/len(hs)
    horizon = hc[:20] / .23**np.arange(20)
    pole = max(abs(hc[i]*.23**(-i)) for i in (-1, -2))
    def sample(sig):
        y = 1-sig
        if abs(y)<.14:
            return poly.polyval(y, horizon)
        if abs(sig)<cut:
            return poly.polyval(sig, endpoint)
        rad = .28*min(abs(y), abs(sig), 1-abs(y))
        grid = ring(y, rad, interior_pts)
        return np.mean(compact_source(grid, ells, ang) + counter(1-grid.y, c))
    val = {v:sample(v) for v in np.unique(nodes.sigma)}
    rhs = nodes.source_rhs(np.array([val[v] for v in nodes.sigma]))
    delta = np.sqrt(6)*(nodes.outgoing(DRIVE, rhs)+contact)
    print(ells, angle, degree, "upper-r minus median", delta, "pole tests", residual, pole, flush=True)
    return dict(ells="".join(str(e) for e in ells), angle=angle, degree=degree, scri_cut=cut,
                angular=ang, circle_pts=interior_pts, upper_minus_median_re=delta.real,
                upper_minus_median_im=delta.imag, scri_negative_power_residual=residual,
                horizon_negative_power_residual=pole, contact_re=contact.real, contact_im=contact.imag)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ells", default="234")
    p.add_argument("--angle", type=float, default=57)
    p.add_argument("--degree", type=int, default=14)
    p.add_argument("--cut", type=float, default=.026)
    p.add_argument("--angular", type=int, default=10)
    p.add_argument("--points", type=int, default=24)
    a = p.parse_args()
    row = solve(tuple(map(int, a.ells)), a.angle, a.degree, a.cut, a.angular, a.points)
    path = DATA / f"stokes_half_jump_{a.ells}_{a.angle:g}_{a.degree}.csv"
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, list(row))
        writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
