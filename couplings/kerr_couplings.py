"""Dimensionless couplings in the spherical strain r(h_plus - i h_cross)/M_f.

Time dependence is exp(-i omega t), with M_f=1. A_n is the complex parent
amplitude in its own spherical harmonic. The reflection-symmetric parent
includes its mirror. The mixed (2,2) coefficient multiplies |A_0|^2 A_0;
at zero spin we use the independent Regge-Wheeler-Zerilli calculation. Z66
and Z76 multiply A_0^3. Overtone and unlike-parent entries include the
multiplicity indicated by the ordinary polynomial in the parent amplitudes.
For instance R44_01 multiplies A_0 A_1 once, and Z66_001 multiplies A_0^2 A_1.

Errors are absolute complex distances from numerical variations, or the
specific diagnostic in the status column. None means no individual error
was recorded. Between samples we interpolate the real and imaginary parts
linearly and return the larger endpoint error. It describes the endpoint
calculations only. No interpolation accuracy has been inferred.
"""
import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

@dataclass(frozen=True)
class Measurement:
    value: complex
    absolute_error: float | None
    status: str

@lru_cache(maxsize=1)
def _tables():
    tables = {}
    for file in ("mixed", "same_sign", "second_order"):
        with (HERE / (file + ".csv")).open(encoding="utf8", newline="") as stream:
            for row in csv.DictReader(stream):
                if file == "mixed":
                    name, re, im, err = "z", row["z_re"], row["z_im"], row["z_err"]
                else:
                    name, re, im, err = row["channel"], row["real"], row["imag"], row["absolute_error"]
                tables.setdefault(name, {})[float(row["chi"])] = Measurement(
                    complex(float(re), float(im)), float(err) if err else None, row["status"])
    return tables

def channels():
    """Names accepted by coupling()."""
    return tuple(sorted(_tables()))

def spins(channel):
    """Computed spin nodes for a channel."""
    return tuple(sorted(_tables()[channel]))

def coupling(channel, chi):
    """Return the complex coefficient and its numerical error at spin chi."""
    series = _tables()[channel]
    x = float(chi)
    nodes = spins(channel)
    if not nodes[0] <= x <= nodes[-1]:
        raise ValueError(f"{channel} requires a spin in [{nodes[0]}, {nodes[-1]}], received {chi}")
    if x in series:
        return series[x]
    j = np.searchsorted(nodes, x)
    lo, hi = nodes[j - 1], nodes[j]
    a, b = series[lo], series[hi]
    weight = (x - lo) / (hi - lo)
    err = None if None in (a.absolute_error, b.absolute_error) else max(a.absolute_error, b.absolute_error)
    return Measurement(a.value + weight * (b.value - a.value), err, f"interpolated ({a.status}, {b.status})")

if __name__ == "__main__":
    for name, spin in [("z", 0), ("z", 0.692085), ("Z66_000", 0.6864), ("R66_220x440", 0.6864)]:
        result = coupling(name, spin)
        print(f"{name}({spin:g}) = {result.value:.7f}   |value| = {abs(result.value):.7f}   error = {result.absolute_error}")
