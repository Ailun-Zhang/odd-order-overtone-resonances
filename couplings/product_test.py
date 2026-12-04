"""Measure the cubic strain coefficient with the fixed-quadratic regression of S12.

time is measured from the remnant-frame |h22| peak in units of initial mass.
mass is M_f/M_i, spin is the dimensionless remnant spin. harmonics[(ell,m)]
contains complex r(h_plus-i h_cross)/M_f on the same increasing time grid.
Supply (2,2), (3,2), (4,4), (5,4), (6,6), and (3,3) for odd-m content.
An omitted (3,3) is taken to vanish by symmetry. Supply samples from at
least +4 to +90 M_i for the auxiliary parent fits. All least squares use the
sample weights of the original uniformly sampled regression (equal per sample).

The fixed coefficients and overtone correction are the ones used to produce
the released NR table. Later measurements are available in kerr_couplings.
The reference theory rotates the complex sample before the componentwise
median. The returned 16th and 84th percentiles describe start time and
overtone depth only. Table S35 also includes resolution, extraction radius
and the change on adding a third (7,6) mode.
"""
from dataclasses import dataclass
from functools import lru_cache
import csv
import json
from pathlib import Path
import numpy as np

if __package__:
    from . import _regression as model
    from . import _leaver
else:
    import _regression as model
    import _leaver

HERE = Path(__file__).resolve().parent

@dataclass(frozen=True)
class Fit:
    coefficient: complex
    modulus_68: tuple[float, float]
    phase_68_deg: tuple[float, float]
    samples: np.ndarray
    start_times: tuple[float, ...]
    overtone_depths: tuple[int, ...]

@lru_cache(maxsize=1)
def _frequency_grid():
    grid = {}
    with (HERE / "frequencies.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            key = tuple(int(row[k]) for k in ("ell", "m", "n"))
            grid.setdefault(float(row["chi"]), {})[key] = complex(float(row["real"]), float(row["imag"]))
    return grid

class _Signal:
    def __init__(self, time, harmonics, mass, spin):
        self.t = np.asarray(time, dtype=float)
        if self.t.ndim != 1 or len(self.t) < 2 or not np.isfinite(self.t).all() or np.any(np.diff(self.t) <= 0):
            raise ValueError("time must be finite, one-dimensional and strictly increasing")
        if self.t[0] > 4 or self.t[-1] < 90:
            raise ValueError("Supply the full parent-fit interval [4,90] in initial-mass units")
        if not np.isfinite(mass) or mass <= 0 or not 0 <= spin < 1:
            raise ValueError("Require finite mass > 0 and 0 <= spin < 1")
        self.mf, self.chi = float(mass), float(spin)
        if model.theory(spin) is None:
            raise ValueError("No fixed S12 quadratic block within 0.002 of this remnant spin")
        self.tau = self.t / mass
        self.modes = {k: np.asarray(v, dtype=complex) for k,v in harmonics.items()}
        missing = {(2,2),(3,2),(4,4),(5,4),(6,6)} - set(self.modes)
        if missing:
            raise ValueError(f"Missing strain harmonics {sorted(missing)}")
        for key, mode in self.modes.items():
            if mode.shape != self.t.shape or not np.isfinite(mode).all():
                raise ValueError(f"Invalid strain samples for harmonic {key}")
        self.modes.setdefault((3,3), np.zeros_like(self.t, dtype=complex))
        self.odd = abs(self.h(3,3)[np.argmin(abs(self.t))]) > 1e-4
        self.one = np.ones_like(self.tau, dtype=complex)
        self.W = dict(_frequency_grid().get(round(self.chi,6), {}))
        self._exponentials = {}

    def h(self, ell, m):
        return self.modes[ell,m]

    def e(self, key):
        if key not in self._exponentials:
            if key not in self.W:
                self.W[key] = _leaver.qnm(*key, round(self.chi,6))
            self._exponentials[key] = np.exp(-1j*self.W[key]*self.tau)
        return self._exponentials[key]

    def mask(self, start, end=70.):
        return (self.t >= start) & (self.t <= end)

def product_test(time, harmonics, mass, spin, start_times=None, overtone_depths=(3,4,5), mixing_depth=1, edition="paper"):
    """Return the ensemble estimate. A depth N includes n=0 through n=N."""
    if edition not in ("paper","extended"):
        raise ValueError("Select paper or extended for the overtone model")
    signal = _Signal(time, harmonics, mass, spin)
    signal.edition = edition
    if start_times is None:
        # These are the four spin-series windows and the 0305 window.
        first = 6 if abs(spin-.692085)<.002 else 12 if spin>.83 else 10 if spin>.78 else 8
        start_times = range(first, first+13, 2)
    starts, depths = tuple(float(x) for x in start_times), tuple(overtone_depths)
    if not starts or not depths or any(not np.isfinite(t) or t>=70 or t<signal.t[0] for t in starts):
        raise ValueError("Provide start times on the grid before +70 M_i and at least one depth")
    if any(not isinstance(n,(int,np.integer)) or not 0<=n<=7 for n in depths) or mixing_depth not in (0,1,2):
        raise ValueError("Supported (6,6) depth is 0 to 7 and (7,6) depth is 0 to 2")
    y, quadratic, cubic, q0 = model.setup(signal)
    zref = model.paper_reference(spin) if edition=="paper" else model.z66_theory(spin)
    samples = []
    for n in depths:
        columns = [signal.e((6,6,k)) for k in range(n+1)]
        columns.extend(signal.e((7,6,k)) for k in range(mixing_depth+1))
        columns.extend([signal.one, cubic])
        for start in starts:
            mask = signal.mask(start)
            if mask.sum() <= len(columns):
                raise ValueError(f"Too few samples after start {start:g}")
            amplitudes, _ = model.lsq(y-q0*quadratic, mask, columns)
            samples.append(amplitudes[-1])
    samples = np.asarray(samples)
    normalized = samples/zref
    median = zref*complex(np.median(normalized.real), np.median(normalized.imag))
    phase = np.angle(normalized,deg=True) + np.angle(zref,deg=True)
    return Fit(median, tuple(np.percentile(abs(samples),[16,84])),
               tuple(np.percentile(phase,[16,84])),samples,starts,depths)

def synthetic_example():
    spin, mass = .686442, .951619
    time = np.arange(0., 91., .1)
    wave = _frequency_grid()[spin]
    def e(ell,m,n):
        return np.exp(-1j*wave[ell,m,n]*time/mass)
    a = .8*e(2,2,0)
    linear44 = .06*e(4,4,0)
    q0 = complex(*model.theory(spin)["Q00"])
    r0 = model.r44_pairs(spin)[0]
    known = .032-.003j
    modes = {(2,2):a, (3,2):0*a, (4,4):r0*a*a+linear44, (5,4):0*a,
             (6,6):known*a**3+q0*a*linear44+.02*e(6,6,0)+.001j*e(7,6,1)+1.e-7}
    return known, product_test(time,modes,mass,spin)

if __name__=="__main__":
    known, result = synthetic_example()
    print(f"Injected {known:.7f}   recovered {result.coefficient:.7f}   fits {len(result.samples)}")
    print("Central 68% in modulus " + " to ".join(f"{x:.7f}" for x in result.modulus_68))
