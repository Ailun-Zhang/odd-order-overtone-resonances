"""Quadratic radial jets of a projected time-domain tone.

The ingoing coefficient is measured at the horizon.  The ordinary radial
equation then fixes derivatives needed by the cubic curvature tensor.  No
outgoing inverse or quadratic response table is used by this extension.
All stored master fields here use unit first-order *strain*.
"""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial import polynomial as pol
from scipy.integrate import solve_ivp

from evolution_td import parent_coefficients
from quadratic_td_sources import CHANNELS, driving_frequency, source_coefficients
from lower_operator import radial_coefficients


DATA = Path(__file__).resolve().parents[2] / "data"


@lru_cache(None)
def counterterms():
    out = {key: (0j, 0j) for key in CHANNELS}
    with (DATA/"cubic_td_quadratic_counterterms.csv").open() as handle:
        for row in csv.DictReader(handle):
            key = int(float(row["l"])), int(float(row["m"]))
            out[key] = (complex(float(row["r_re"]), float(row["r_im"])),
                        complex(float(row["r2_re"]), float(row["r2_im"])))
    return out


def channel(l, m):
    return {"parent": parent_coefficients(), "p": counterterms()[l, m]}


def rescale_polynomial(coef, center, radius):
    """Coefficients of P(center+radius*t) for low-degree operator polynomials."""
    return pol.Polynomial(coef)(pol.Polynomial([center, radius])).coef


class LowerMode:
    """Extend a time-fitted horizon datum along the real radial interval."""
    def __init__(self, key, horizon):
        self.key = key
        l, m = key
        self.a, self.b, self.c, den = radial_coefficients(l, driving_frequency(m))
        # Work in the radial y-pencil, half the real-slice sigma pencil;
        # also convert a unit-master squared driver to unit strain squared.
        src = source_coefficients(l, m)[0]/12
        self.rhs = pol.polymul(src, den)
        keep = np.flatnonzero(abs(self.rhs) > 1e-19)
        self.rhs = self.rhs[:keep[-1]+1]
        co = np.zeros(81, complex)
        co[0] = horizon
        for k in range(len(co)-1):
            v = self.rhs[k] if k<len(self.rhs) else 0j
            for deriv, op in enumerate((self.c,self.b,self.a)):
                for j, weight in enumerate(op):
                    i = k+deriv-j
                    if deriv<=i<=k:
                        scale = (1,i,i*(i-1))[deriv]
                        v -= weight*scale*co[i]
            co[k+1] = v/((k+1)*(self.a[1]*k+self.b[0]))
        self.horizon = co
        self.dhorizon = pol.polyder(co)
        def rhs(y, z):
            u, du = z
            return [du, (pol.polyval(y,self.rhs)-pol.polyval(y,self.b)*du-
                         pol.polyval(y,self.c)*u)/pol.polyval(y,self.a)]
        self.ode = rhs
        start = .09
        init = [pol.polyval(start,p) for p in (self.horizon,self.dhorizon)]
        self.sol = solve_ivp(rhs,(start,.992),init,dense_output=True,
                             rtol=3e-12,atol=1.5e-14,method="DOP853")
        if not self.sol.success:
            raise ArithmeticError(self.sol.message)

    def amplitude(self, y):
        """Regulated master and y derivative (possibly on a short complex leg)."""
        if abs(y)<.16:
            return np.array([pol.polyval(y,p) for p in (self.horizon,self.dhorizon)])
        base = y.real
        if base>.992:
            raise ValueError("Use the scri expansion at this radius")
        if base<.09:
            base=.09
        v = self.sol.sol(base)
        delta = y-base
        if abs(delta)<1e-15:
            return v
        leg = solve_ivp(lambda t,z:delta*np.asarray(self.ode(base+delta*t,z)),(0,1),v,
                        rtol=3e-12,atol=1.5e-14,method="DOP853")
        if not leg.success:
            raise ArithmeticError(leg.message)
        return leg.y[:,-1]

    def local_values(self, center, radius, directions):
        """Analytic jets on a Cauchy disk using the local sourced radial ODE."""
        y = center+radius*directions
        if abs(center)+radius<.22 or (center==0 and radius<=.3):
            return pol.polyval(y,self.horizon),pol.polyval(y,self.dhorizon)
        a,b,c = [rescale_polynomial(op,center,radius) for op in (self.a,self.b,self.c)]
        rhs = np.fft.fft(pol.polyval(y,self.rhs))/len(y)
        b = radius*b
        c = radius**2*c
        # The Einstein source uses five radial derivatives at most. A finite
        # Taylor jet preserves those exactly. Extending the local recurrence
        # to the Nyquist index can excite an exponentially subdominant
        # infinity solution on complex arcs, which then aliases into the
        # mean of nonlinear products even though its central jet is tiny.
        co = np.zeros(min(len(y),12),complex)
        co[0], du = self.amplitude(center)
        co[1] = radius*du
        for k in range(len(co)-2):
            val = radius**2*rhs[k]
            for order, op in enumerate((c,b,a)):
                for j, coeff in enumerate(op):
                    i = k+order-j
                    if order<=i<k+2:
                        val -= coeff*co[i]*(1,i,i*(i-1))[order]
            co[k+2] = val/(a[0]*(k+2)*(k+1))
        return pol.polyval(directions,co),pol.polyval(directions,pol.polyder(co))/radius


class Stage:
    """A batch of exterior Cauchy rings with fixed lower-order data."""
    def __init__(self, horizon):
        self.modes = {k:LowerMode(k,v) for k,v in horizon.items()}
        self.current = {}

    def rings(self, centers, radii, directions):
        self.current = {}
        for key, mode in self.modes.items():
            vals = [mode.local_values(y,r,directions) for y,r in zip(centers,radii)]
            self.current[key] = tuple(np.concatenate(q) for q in zip(*vals))


ACTIVE = None


def factored_masters(l,m,r,*,derivative=0):
    """Convert the unit-strain regulated metric master to the raw MP master."""
    v,vy = ACTIVE.current[l,m]
    r = np.asarray(r)
    a,b = counterterms()[l,m]
    if not (a or b):
        return vy*2/r**2 if derivative else v
    y = 1-2/r
    p = parent_coefficients()[:1000]/np.sqrt(6)
    other = p if m else p.conj()
    p1,p2 = pol.polyval(y,p),pol.polyval(y,other)
    coef = r*(a+b*r)
    if not derivative:
        return v-coef*p1*p2
    dy = pol.polyval(y,pol.polyder(p))*p2+p1*pol.polyval(y,pol.polyder(other))
    return (vy-coef*dy)*2/r**2-(a+2*b*r)*p1*p2
