"""Single-parity and single-helicity l=2 parents for chiral channel tests (M=1, e^{-i w t}).

Even parent E: existing Zerilli Leaver series (unit spherical strain, H-=H+=1).
Odd parent O: Regge-Wheeler Leaver series used as the CPM master, scaled by ODD_SCALE so that H-=1 (then H+=-1).
U=(E+O)/2 has H+=0 (KY's Teukolsky mode q); B=(E-O)/2 has H-=0 (conjugated contribution of the reflected mode).
Mirror slots use the literal complex conjugates Ebar, Obar; there U-=(Ebar-Obar)/2=conj(B+), B-=(Ebar+Obar)/2=conj(U+).
"""
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import sympy as sp
from numpy.polynomial import polynomial as P
from scipy.signal import lfilter
WORK = Path(__file__).resolve().parents[1]
for d in ("", "quadratic", "einstein", "resolvent", "volume"):
    sys.path.insert(0, str(WORK / d))
import mixed_inputs as MI
from projections import even_metric, odd_metric, ylm
from radial import reconstruction

FREQ = MI.FREQ
ODD_SCALE = 1j  # placeholder, fixed by check_norm(); CPM(scri)=ODD_SCALE/sqrt(6)


@lru_cache(None)
def rw_series(n, frequency):
    """Same Leaver RW recurrence as solve_quadratic.linear_parent, value 1 at scri (y=1)."""
    indices = np.arange(n + 1)
    rho = -2j * frequency
    up = indices**2 + (2*rho + 2)*indices + 2*rho + 1
    diag = -(2*indices**2 + (8*rho + 2)*indices + 8*rho**2 + 4*rho + 3)
    lo = (indices + 2*rho)**2 - 4
    ratios = np.zeros(n + 1, complex)
    ratios[n] = 1 - np.sqrt(-4j * frequency / n) + (-0.75 - 4j*frequency)/n
    for j in range(n, 0, -1):
        ratios[j-1] = -lo[j]/(diag[j] + up[j]*ratios[j])
    rw = np.r_[1+0j, np.cumprod(ratios[:-1])]
    return rw / sum(rw)


def series(kind, label):
    """Factored master series in y (value at scri: even 1, odd ODD_SCALE) before the 1/sqrt(6)."""
    w1 = label[-1] == "1"
    if kind == "E":
        c = MI.parent(label[-1]).copy()
        c = c if not label.startswith("c") else c  # MI.parent already conjugates mirrors
        return MI.parent(label)
    c = rw_series(2750, MI.W1 if w1 else MI.W) * ODD_SCALE
    return c.conj() if label.startswith("c") else c


def emm(label):
    return -2 if label.startswith("c") else 2


@lru_cache(None)
def odd_reconstruction():
    """RW-gauge odd metric (h_t, h_r) from the CPM master z, zp=dz/dr; jets via the RW equation."""
    r, w, z, zp = sp.symbols("r w z zp")
    f = 1 - 2/r
    V = f*(6/r**2 - 6/r**3)
    zpp = ((V - w*w)*z - f*sp.diff(f, r)*zp)/(f*f)
    def dr(e):
        return sp.together(sp.diff(e, r) + sp.diff(e, z)*zp + sp.diff(e, zp)*zpp)
    ht = f*(z + r*zp)/2
    hr = -sp.I*w*r*z/(2*f)
    out = []
    for val in (ht, hr):
        d1 = dr(val)
        out.extend((val, d1, dr(d1)))
    return sp.lambdify((r, w, z, zp), out, "numpy", cse=True)


def radial_jets(kind, label, grid):
    """Phase-factored radial jets on a grid with y, r, yp, hp attributes."""
    w = FREQ[label]
    c = series(kind, label)
    v = MI.series_eval(c, grid.y)/np.sqrt(6)
    vr = grid.yp*MI.series_eval(c, grid.y, 1)/np.sqrt(6) + 1j*w*grid.hp*v
    if kind == "E":
        return np.asarray(reconstruction()(grid.r, w, v, vr)).reshape(4, 3, len(grid.r))
    return np.asarray(odd_reconstruction()(grid.r, w, v, vr)).reshape(2, 3, len(grid.r))


def metric(kind, label, grid, u):
    """Metric jet tuple on (radius x angle) points, as phase_source.fourier_mode."""
    jets = radial_jets(kind, label, grid)
    nr = jets.shape[2]
    ex = np.repeat(jets, len(u), axis=2)
    fn = even_metric if kind == "E" else odd_metric
    return fn(np.tile(u, nr), 2, emm(label), FREQ[label], ex)


def combine(parts):
    """Linear combination [(coef, metric tuple)] of metric jet tuples."""
    out = None
    for c, m in parts:
        if c == 0:
            continue
        t = tuple(c*x for x in m)
        out = t if out is None else tuple(a+b for a, b in zip(out, t))
    return out


HEL = {  # helicity -> {parity: coefficient}, positive (+) and mirror (-) slots
    ("U", "+"): {"E": .5, "O": .5}, ("B", "+"): {"E": .5, "O": -.5},
    ("U", "-"): {"E": .5, "O": -.5}, ("B", "-"): {"E": .5, "O": .5}}
