"""Reproduce the linear matching numbers and review pages used for Part C.

Run from this project with Python 3.12. The optional --pages fetches the v1 paper.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import argparse
import csv
from pathlib import Path
import sys

from mpmath import mp


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
ZDM = (_RELEASE_ROOT / 'spectrum/ladder') / "work" / "zdm"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ZDM))
from matched import cubic, shifts


def matching():
    mp.dps = 65
    delta = mp.mpf("2.0509289661779879246740239")
    m = 2
    # Closed form for |b_0^(1)| obtained using the gamma reflection formula.
    size = (mp.exp(-mp.pi * delta) * mp.cosh(mp.pi * (m - delta))
            / mp.cosh(mp.pi * (m + delta))
            * mp.sqrt(2 * delta * mp.sinh(2 * mp.pi * delta) / mp.pi))
    # A+/A- are coefficients of x^(-1/2-s +/- i delta), x=r-1.
    s = -2
    far_ratio = (mp.exp(-mp.pi * delta)
                 * abs(mp.gamma(mp.mpf(1) / 2 - s - 1j * (m + delta))
                       / mp.gamma(mp.mpf(1) / 2 - s - 1j * (m - delta))))
    ratio = mp.sqrt(1 + 4 * delta**2)
    print('B, |b1|, |A-/A+|, log-epsilon period, floor range in widths')
    print([mp.nstr(v, 14) for v in (size, size * ratio, far_ratio,
           mp.pi / delta, size * (ratio - 1) / mp.mpf('1.5'),
           size * (ratio + 1) / mp.mpf('1.5'))])
    columns = ['epsilon', 'b0_first_re', 'b0_first_im', 'b1_first_re',
               'b1_first_im', 'scaled_detuning_re', 'scaled_detuning_im',
               'detuning_over_width', 'linearized_detuning_over_width']
    with (DATA / 'gravity_linear_matching.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(columns)
        for eps_text in ('1e-5', '1e-6', '1e-7', '1e-8', '1e-9', '1e-10'):
            eps = mp.mpf(eps_text)
            first, roots = shifts(mp.sqrt(1 - eps**2), delta, (0, 1), m, s)
            assert abs(abs(first[0]) - size) < mp.mpf('1e-60')
            assert abs(first[1] - (1 - 2j * delta) * first[0]) < mp.mpf('1e-60')
            det = cubic(roots)
            values = [first[0].real, first[0].imag, first[1].real, first[1].imag,
                      det.real, det.imag, abs(det) / (mp.mpf('1.5') - roots[1].imag),
                      abs(cubic(first)) / mp.mpf('1.5')]
            writer.writerow([eps_text] + [mp.nstr(v, 18) for v in values])


def digitize_coupling(page):
    """Read the 17-point circle trace in v1 Fig. 3 and join continued_fractions's two poles."""
    import numpy as np
    drawings = page.get_drawings()
    # The centers at every 0.1 in spin must coincide with the circled trace.
    path = drawings[4]['items']
    points = [path[0][1]] + [segment[2] for segment in path]
    assert len(points) == 17 and all(seg[0] == 'l' for seg in path)
    for point, marker in zip(points[::2], drawings[20:29], strict=True):
        box = marker['rect']
        assert all(item[0] == 'c' for item in marker['items'])
        assert abs(point.x - (box.x0 + box.x1) / 2) < .001
        assert abs(point.y - (box.y0 + box.y1) / 2) < .001
    x0 = drawings[10]['rect'].x0
    x4 = drawings[14]['rect'].x0
    y0 = drawings[17]['rect'].y0
    y2 = drawings[19]['rect'].y0
    # End ticks 0.4 and 0.10, calibrated against both visual axes.
    z = np.array([.4 * (x - x0) / (x4 - x0) + 1j * .1 * (y - y0) / (y2 - y0)
                  for x, y in points])
    frequencies = []
    for n in (0, 1):
        source = (_RELEASE_ROOT / 'spectrum/continued_fractions') / 'data' / f'qnm_22{n}.csv'
        with source.open(newline='') as stream:
            poles = {round(float(rec['chi']), 7): complex(float(rec['Re']), float(rec['Im']))
                     for rec in csv.DictReader(stream)}
        frequencies.append(np.array([poles[k / 20] for k in range(17)]))
    w0, w1 = frequencies
    delta = 2 * w0 - w0.conjugate() - w1
    prod = delta * z
    exponent = np.polyfit(-np.log(abs(delta)), np.log(abs(z)), 1)[0]
    print('Fig. 3 chi 0 to .8 endpoint |Z| and |Delta|, log-log slope, min/max |Delta Z|')
    print(abs(z[[0, -1]]), abs(delta[[0, -1]]), exponent, min(abs(prod)), max(abs(prod)))
    with (DATA / 'gravity_ky_fig3_detuning.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['chi', 'Z_re_fig3', 'Z_im_fig3', 'abs_Z_fig3', 'Delta_re',
                         'Delta_im', 'abs_Delta', 'Delta_Z_re', 'Delta_Z_im', 'abs_Delta_Z'])
        for k, (zk, dk, pk) in enumerate(zip(z, delta, prod, strict=True)):
            writer.writerow([k / 20, zk.real, zk.imag, abs(zk), dk.real, dk.imag,
                             abs(dk), pk.real, pk.imag, abs(pk)])


def source_pages():
    import fitz
    import requests
    uri = 'https://arxiv.org/pdf/2610.20547v1'
    response = requests.get(uri, timeout=30)
    response.raise_for_status()
    directory = DATA / 'gravity_source_pages'
    directory.mkdir(exist_ok=True)
    with fitz.open(stream=response.content, filetype='pdf') as doc:
        print(f'{len(doc)} pages, creator {doc.metadata.get("creator")}')
        digitize_coupling(doc[3])
        for number in [2, 4, 6, 7]:
            page = doc[number - 1]
            destination = directory / f'KY_v1_p{number:02d}.jpg'
            page.get_pixmap(dpi=300, alpha=False).save(destination, jpg_quality=85)
            print(number, len(page.get_text()), destination.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pages', action='store_true')
    options = parser.parse_args()
    matching()
    if options.pages:
        source_pages()

