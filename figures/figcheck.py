"""Automatic checks for publication figures.

Usage inside a plotting script, after the figure is complete:
    from figcheck import check_and_save
    check_and_save(fig, "figB_landscape", outdir)
Reports: text boxes overlapping each other, text outside the canvas, tick labels
colliding with axis labels, and the fraction of each axes area occupied by data.
Writes PDF (vector) plus PNG at 300 dpi and 600 dpi for visual inspection.
"""
from pathlib import Path
import itertools
import numpy as np


def _text_artists(fig):
    texts = []
    for t in fig.findobj(match=lambda a: hasattr(a, "get_window_extent") and a.__class__.__name__ in ("Text", "Annotation")):
        if t.get_visible() and t.get_text().strip():
            texts.append(t)
    return texts


def check(fig, tol_px=1.0):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    texts = _text_artists(fig)
    boxes = [(t, t.get_window_extent(renderer)) for t in texts]
    problems = []
    for t, b in boxes:
        if b.x0 < -tol_px or b.y0 < -tol_px or b.x1 > W + tol_px or b.y1 > H + tol_px:
            problems.append(f"outside canvas: '{t.get_text()[:40]}'")
    for (t1, b1), (t2, b2) in itertools.combinations(boxes, 2):
        if b1.overlaps(b2):
            ov_w = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            ov_h = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if ov_w > tol_px and ov_h > tol_px:
                problems.append(f"overlap: '{t1.get_text()[:30]}' <-> '{t2.get_text()[:30]}'")
    fill = {}
    for i, ax in enumerate(fig.axes):
        xs, ys = [], []
        for line in ax.get_lines():
            x, y = line.get_xdata(), line.get_ydata()
            if len(x):
                xs.append(np.asarray(x, float)); ys.append(np.asarray(y, float))
        for coll in ax.collections:
            off = coll.get_offsets()
            if len(off):
                xs.append(np.asarray(off[:, 0], float)); ys.append(np.asarray(off[:, 1], float))
        if xs:
            x = np.concatenate(xs); y = np.concatenate(ys)
            m = np.isfinite(x) & np.isfinite(y)
            if m.any():
                (xl, xr), (yb, yt) = ax.get_xlim(), ax.get_ylim()
                tx = ax.transScale + ax.transLimits
                pts = tx.transform(np.c_[x[m], y[m]])
                fx = float(np.ptp(np.clip(pts[:, 0], 0, 1))); fy = float(np.ptp(np.clip(pts[:, 1], 0, 1)))
                fill[f"axes{i}"] = (round(fx, 3), round(fy, 3))
                if fx < 0.6 or fy < 0.6:
                    problems.append(f"axes{i}: data span only {fx:.2f} x {fy:.2f} of the plot box")
    return problems, fill


def check_and_save(fig, name, outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    problems, fill = check(fig)
    fig.savefig(outdir / f"{name}.pdf")
    fig.savefig(outdir / f"{name}_300dpi.png", dpi=300)
    fig.savefig(outdir / f"{name}_600dpi.png", dpi=600)
    report = [f"figure {name}: size {fig.get_size_inches()} in", f"data fill per axes: {fill}"]
    report += problems if problems else ["no automatic problems found"]
    (outdir / f"{name}_check.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    return problems
