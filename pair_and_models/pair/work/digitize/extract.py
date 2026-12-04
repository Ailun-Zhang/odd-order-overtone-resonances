"""Recover KY Fig. 3 from native PDF paths. Run with Python 3.12 from any directory."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import hashlib
import itertools
import re
from pathlib import Path

import fitz
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / 'data'
PDF = HERE / 'ky_v1.pdf'
URL = 'https://arxiv.org/pdf/2610.20547v1'
SHA = '447c35079a413e81bfe03d5b973f5b00f2242383c9915e803e05747bcd718712'
CHANNELS = ('00c0', '00c1', '01c0', '01c1', '11c0', '11c1')
SHAPES = ('circle', 'square', 'diamond', 'triangle_up', 'triangle_down', 'plus')
SPINS = np.arange(17)/20
T = .692085
TABLE = np.array([.233595+.065330j, .096999+.039882j, .340243+.023463j,
                  .107680+.018397j, .120259-.042836j, .032206-.014807j])
NUM = r'(-?\d+(?:\.\d+)?)'
VERTEX = rf'^{NUM} {NUM} ([ml])$'
PATH = r'((?:^[\d.\-]+ [\d.\-]+ [ml]\n){17})\nS'
TICK = rf'^{NUM} {NUM} m\n{NUM} {NUM} l\n\nB\n1 w\nq\n1 0 -0 1 {NUM} {NUM} cm\nBT'


def open_source():
    if not PDF.exists():
        raise SystemExit("Run python fetch_data.py comparison from the release root")
    assert hashlib.sha256(PDF.read_bytes()).hexdigest() == SHA
    doc = fitz.open(PDF)
    assert len(doc) == 11 and 'FIG. 3.' in doc[3].get_text()
    return doc


def axis_calibration(strokes, label_origins, values, label_offset):
    # Fixed-width tick-label translations have ten decimal places. The
    # inferred font offsets bring each label onto its independently drawn
    # tick, within rounding of the six-place vector stroke.
    label_ticks = label_origins + label_offset
    assert np.all(abs(label_ticks - strokes) <= 5.0001e-7)
    slope, origin = np.polyfit(values, label_ticks, 1)
    assert np.max(abs(values*slope + origin - label_ticks)) < 1e-9
    return slope, origin


def error_bound(raw, measured, strokes, limits, vertex_error):
    # Bound the inverse affine map using only the extreme tick strokes,
    # independent of the high-precision tick-label placement. All extrema
    # occur at corners, including for values outside the displayed tick range.
    corners = []
    for sa, sb, sp in itertools.product((-1, 1), repeat=3):
        p0 = strokes[0] + sa*5.0001e-7
        p1 = strokes[-1] + sb*5.0001e-7
        vp = raw + sp*vertex_error
        corners.append(limits[0] + (limits[1]-limits[0])*(vp-p0)/(p1-p0))
    return max(abs(v-measured) for v in corners) + 1e-14


def read_vectors(page):
    # Work in the unrotated form itself to avoid the float32 page-space path.
    xrefs = [o[0] for o in page.get_xobjects() if o[1:3] == ('Im2', 0)]
    assert len(xrefs) == 1
    raw = page.parent.xref_stream(xrefs[0]).decode('latin1')
    paths = re.findall(PATH, raw, flags=re.M)
    ticks = np.array(re.findall(TICK, raw, flags=re.M), dtype=float)
    xt = ticks[np.isclose(ticks[:, 1]-ticks[:, 3], 3)]
    yt = ticks[np.isclose(ticks[:, 0]-ticks[:, 2], 3)]
    assert len(paths) == 6 and len(xt) == len(yt) == 5
    sx, x0 = axis_calibration(xt[:, 0], xt[:, 4], np.arange(5)/10, 5.5)
    sy, y0 = axis_calibration(yt[:, 1], yt[:, 5], np.arange(-2, 3)/20, 2.9453125)
    print(f'x0, sx = {x0:.11f}, {sx:.11f} pt; y0, sy = {y0:.11f}, {sy:.11f} pt')

    data, rows = [], []
    max_mismatch = np.zeros(2)
    for k, (channel, path) in enumerate(zip(CHANNELS, paths)):
        vertices = re.findall(VERTEX, path, flags=re.M)
        assert [v[2] for v in vertices] == ['m']+['l']*16
        xy = np.array([[a, b] for a, b, op in vertices], dtype=float)
        translations = re.findall(rf'1 0 0 1 {NUM} {NUM} cm /P{k} Do', raw)
        # Within one channel, each marker is translated relative to its
        # predecessor. The first marker starts a fresh graphics state.
        assert len(translations) == 9
        centers = np.cumsum(np.array(translations, dtype=float), axis=0)
        difference = np.max(abs(centers-xy[::2]), axis=0)
        max_mismatch = np.maximum(max_mismatch, difference)
        assert np.max(difference) <= 5.01e-7
        xy[::2] = centers
        z = (xy[:, 0]-x0)/sx + 1j*(xy[:, 1]-y0)/sy
        data.append(z)
        for j, (chi, (x, y), v) in enumerate(zip(SPINS, xy, z)):
            vp_err = (j//2+1)*5.1e-11 if j%2 == 0 else 5.0001e-7
            er = error_bound(x, v.real, xt[:, 0], (0, .4), vp_err)
            ei = error_bound(y, v.imag, yt[:, 1], (-.1, .1), vp_err)
            rows.append(dict(channel=channel, chi=f'{chi:.2f}', z_re=f'{v.real:.14g}',
                             z_im=f'{v.imag:.14g}', pdf_bound_re=f'{er:.7g}',
                             pdf_bound_im=f'{ei:.7g}',
                             pdf_geometry='marker_center' if j%2 == 0 else 'line_vertex',
                             marker_shape=SHAPES[k]))
    print('Maximum absolute path/marker displacement in x,y [pt]', max_mismatch)
    return data, rows


def verify_page_space(page, data):
    # Independent readback uses MuPDF's transformed page-coordinate drawing
    # list, including the y-axis reversal; infer axes from actual tick strokes.
    drawings = {p['seqno']: p for p in page.get_drawings()}
    xt = [drawings[k]['rect'].x0 for k in (11, 14, 17, 20, 23)]
    yt = [drawings[k]['rect'].y0 for k in (27, 30, 33, 36, 39)]
    sx, x0 = np.polyfit(np.arange(5)/10, xt, 1)
    sy, y0 = np.polyfit(np.arange(-2, 3)/20, yt, 1)
    worst = 0
    for seq, z in zip(range(5, 11), data):
        lines = drawings[seq]['items']
        assert len(lines) == 16 and all(line[0] == 'l' for line in lines)
        pts = [line[1] for line in lines] + [lines[-1][2]]
        check = np.array([(p.x-x0)/sx + 1j*(p.y-y0)/sy for p in pts])
        worst = max(worst, np.max(abs(check-z)))
    print(f'MuPDF page-space cross-check, max |difference| = {worst:.3g}')
    assert worst < 3e-7


def verify_table_text(page):
    # All six Table I rows have their own text blocks; use the first decimal
    # pair of each after the product glyphs. Signs have been checked visually.
    tab_rows = []
    for block in page.get_text('blocks'):
        if block[0] < 310 or block[1] < 568:
            continue
        text = block[4].replace('\u2212', '-')
        vals = re.findall(r'[+\-]?\d+\.\d{6}\b', text)
        if len(vals) == 6:
            tab_rows.append(complex(float(vals[0]), float(vals[1])))
    assert np.array_equal(tab_rows, TABLE)


def check_table(data):
    rows = []
    for channel, z, table in zip(CHANNELS, data, TABLE):
        cubic = CubicSpline(SPINS, z)(T)
        linear = np.interp(T, SPINS, z)
        pchip = PchipInterpolator(SPINS, z.real)(T) + 1j*PchipInterpolator(SPINS, z.imag)(T)
        omit = []
        for j in (13, 14):
            keep = np.arange(len(z)) != j
            omit.append(abs(CubicSpline(SPINS[keep], z[keep])(SPINS[j]) - z[j]))
        rows.append(dict(channel=channel, chi=T, tab_re=table.real, tab_im=table.imag,
                         spline_re=cubic.real, spline_im=cubic.imag,
                         spline_abs_err=abs(cubic-table), spline_rel_err=abs((cubic-table)/table),
                         linear_re=linear.real, linear_im=linear.imag, linear_abs_err=abs(linear-table),
                         pchip_re=pchip.real, pchip_im=pchip.imag, pchip_abs_err=abs(pchip-table),
                         spline_omit_chi065_abs_err=omit[0], spline_omit_chi070_abs_err=omit[1]))
    return rows


def write(name, rows):
    with (DATA/name).open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def render(doc):
    for i in (3, 6):
        print(f'Page {i+1}: {len(doc[i].get_text())} text characters')
        doc[i].get_pixmap(dpi=300, alpha=False).save(HERE/f'ky_v1_p{i+1:02}.png')
    for i, rect, name in [(3, (44, 48, 301, 300), 'fig3_crop.png'),
                          (6, (313, 408, 568, 706), 'table1_crop.png')]:
        doc[i].get_pixmap(dpi=300, clip=fitz.Rect(rect), alpha=False).save(HERE/name)


def main():
    DATA.mkdir(exist_ok=True)
    with open_source() as doc:
        render(doc)
        data, rows = read_vectors(doc[3])
        verify_page_space(doc[3], data)
        verify_table_text(doc[6])
    checks = check_table(data)
    write('ky_fig3_z22.csv', rows)
    write('ky_fig3_table1_check.csv', checks)
    for row in checks:
        print(row['channel'], f"{row['spline_re']:+.8f}{row['spline_im']:+.8f}i",
              f"spline abs error {row['spline_abs_err']:.4g}; linear {row['linear_abs_err']:.4g}")


if __name__ == '__main__':
    main()

