"""Raw compact cubic sources by intermediate metric.

The bilinear tensor is the coefficient of two independent first powers. This
avoids subtracting two cubic tensors when isolating one exchange channel.
"""
from pathlib import Path
import sys
import numpy as np

WORK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(WORK / "resolvent"))
from coupled_metric import DRIVE, DATA, freq, metric_fields
from curvature import ZERO, ORDERS, einstein
from phase_source import (Grid, first_metric, fourier_mode, projections,
                          quadrature, background)
from projections import master_source
from radial_fields import factored_masters


CHANNELS = [(4, 4), (0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]
NAMES = ["direct", "44", "00", "10", "20", "30", "40"]
BILINEAR = (ZERO, (1, 0), (0, 1), (1, 1))


def compact_source(grid, u, weights, effective):
    q = projections(grid.r, u, weights, effective, 2, 2)
    dq = {name: grid.dr(DRIVE, values) for name, values in q.items()}
    return grid.r**2 * master_source(grid.r, 2, DRIVE, q, dq)[0]


def second_jet(grid, u, weights, pure, ell, m):
    key = (2, 0) if m else (1, 1)
    q = projections(grid.r, u, weights, -pure[key], ell, m)
    w = freq(m)
    master = dmaster = None
    if ell >= 2:
        master = factored_masters(ell, m, grid.r)
        dmaster = factored_masters(ell, m, grid.r, derivative=1) + 1j*w*grid.hp*master
    fields = metric_fields(grid, (ell, m), q, master, dmaster)
    jets = []
    for values in fields:
        first = grid.dr(w, values)
        jets.append([values, first, grid.dr(w, first)])
    return fourier_mode(ell, m, w, np.asarray(jets), u)


def raw_pieces(grid, angular=10, check_total=False, projector=compact_source):
    """Return compact MP sources in ordinary powers, shape (7, nr).

    MP is applied as the same linear expression to each tensor.
    The full cubic stress conservation identity holds for the sum.
    """
    u, weights = quadrature(angular)
    bg = background(np.repeat(grid.r, len(u)), np.tile(u, len(grid.r)))
    plus = first_metric(grid, u, 1)
    minus = first_metric(grid, u, -1)
    base = {ZERO: bg, (1, 0): plus, (0, 1): minus}
    pure = einstein(base, ORDERS)
    parts = [projector(grid, u, weights, -pure[2, 1])]
    for ell, m in CHANNELS:
        metric = second_jet(grid, u, weights, pure, ell, m)
        g = {ZERO: bg, (1, 0): minus if m else plus, (0, 1): metric}
        eff = -einstein(g, BILINEAR)[1, 1]
        parts.append(projector(grid, u, weights, eff))
        if check_total:
            key = (2, 0) if m else (1, 1)
            base[key] = (tuple(a+b for a, b in zip(base[key], metric))
                         if key in base else metric)
    if check_total:
        parts.append(projector(grid, u, weights, -einstein(base, ORDERS)[2, 1]))
    return np.asarray(parts)


def circle_values(centers, *, n=24, step=.30, angular=10, batch=2, check_total=False,
                  source_fn=None):
    centers = np.asarray(centers, complex)
    phase = np.exp(2j*np.pi*np.arange(n)/n)
    modes = np.fft.fftfreq(n, d=1/n)
    means = []
    for start in range(0, len(centers), batch):
        nodes = centers[start:start+batch, None]
        radius = step*np.minimum.reduce([abs(nodes), abs(1-nodes), 1-abs(nodes)])
        if radius.min() <= 0:
            raise ValueError("radial circle touches the edge of the parent Taylor disk")
        t = radius*phase
        def derivative(v):
            return (np.fft.ifft(np.fft.fft(v.reshape(-1, n), axis=1)*modes, axis=1)/t).ravel()
        g = Grid((nodes+t).ravel(), derivative)
        pieces = raw_pieces(g, angular, check_total) if source_fn is None else source_fn(g,angular)[None,:]
        means.append(pieces.reshape(len(pieces), -1, n).mean(axis=2))
    return np.concatenate(means, axis=1)

