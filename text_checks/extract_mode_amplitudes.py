"""Extract decay-corrected series from the vector figure of Dyer and Moore. Pass input PDF and output CSV."""
import sys, re, csv
import numpy as np
import fitz

pdf, out = sys.argv[1], sys.argv[2]
if not __import__("pathlib").Path(pdf).is_file(): raise SystemExit("Acquire the published figure with python fetch_data.py published-modes.")
page = fitz.open(pdf)[0]
spans = []
for b in page.get_text("dict")["blocks"]:
    for l in b.get("lines", []):
        for s in l["spans"]:
            t = s["text"].strip()
            if t:
                spans.append((t, s["bbox"]))
# spines: black stroked rectangles/lines of width 0.5 -> panel frames
dr = page.get_drawings()
frames = []
for d in dr:
    if d.get("type") == "s" and d.get("color") == (0.0, 0.0, 0.0):
        r = d["rect"]
        frames.append(r)
xs = sorted(set(round(r.x0, 1) for r in frames) | set(round(r.x1, 1) for r in frames))
ys = sorted(set(round(r.y0, 1) for r in frames) | set(round(r.y1, 1) for r in frames))
print("frame x edges", xs); print("frame y edges", ys)
# x tick labels '0','20','40','60' on the bottom row: centres
xt = sorted([((b[0] + b[2]) / 2, int(t)) for t, b in spans if t in ("0", "20", "40", "60") and b[1] > 110 and b[3] < 130])
print("x tick label centres", xt)
panels = []
# group into three panels of four labels
for k in range(0, len(xt), 4):
    grp = xt[k:k + 4]
    px = np.array([g[0] for g in grp]); val = np.array([g[1] for g in grp], float)
    a, b0 = np.polyfit(px, val, 1)
    panels.append((px.min() - 3, px.max() + 3, a, b0))
    print("panel x map: t0 = %.5f * x + %.4f, residual %.3f" % (a, b0, np.abs(a * px + b0 - val).max()))
# y decade labels: the '10' spans left of the first panel, with exponent spans nearby
tens = sorted([(b[1] + b[3]) / 2 for t, b in spans if t == "10" and b[2] < 40])
expo = sorted([((b[1] + b[3]) / 2, t) for t, b in spans if re.fullmatch(r"[\u2212-]?\d", t) and b[0] > 28 and b[2] < 42 and b[3] < 118])
print("y '10' label centres", tens); print("exponent spans", [(round(y, 2), t.replace("\u2212", "-")) for y, t in expo])
# major y ticks: use black tick marks at the left spine of panel 1 (longer ones). Fall back to label centres.
dec = [2, 1, 0, -1, -2]
ylab = np.array(tens[:5])
ay, by = np.polyfit(ylab, np.array(dec, float), 1)
print("y map (labels): log10 = %.5f * y + %.4f, residual %.3f dex" % (ay, by, np.abs(ay * ylab + by - dec).max()))
# refine with tick marks: horizontal short black segments starting at the left frame edge
ticks = []
for d in dr:
    if d.get("color") == (0.0, 0.0, 0.0) and d.get("type") == "fs":
        r = d["rect"]
        if abs(r.y1 - r.y0) < 0.6 and abs(r.x0 - xs[0]) < 0.6:
            ticks.append((r.y0 + r.y1) / 2 if True else 0)
            ticks[-1] = ((r.y0 + r.y1) / 2, r.x1 - r.x0)
ticks = sorted(ticks)
major = [y for y, w in ticks if w > max(w for _, w in ticks) - 0.3]
print("left-spine ticks:", len(ticks), "major:", [round(y, 2) for y in major])
if len(major) >= 5:
    maj = np.array(major)
    pred = np.round(ay * maj + by)
    ay, by = np.polyfit(maj, pred, 1)
    print("y map (major ticks): log10 = %.6f * y + %.5f, residual %.4f dex" % (ay, by, np.abs(ay * maj + by - pred).max()))

def panel_of(x):
    for i, (x0, x1, a, b0) in enumerate(panels):
        if x0 - 5 <= x <= x1 + 5:
            return i
    return None

rows = []
names = {(0.224, 0.329, 0.439): "blue22", (0.645, 0.788, 0.653): "green44", (0.914, 0.875, 0.514): "yellow66", (0.761, 0.424, 0.533): "pink_nl"}
for d in dr:
    if d.get("type") != "s" or d.get("color") is None:
        continue
    col = tuple(round(c, 3) for c in d["color"])
    if col not in names:
        continue
    pts = []
    for it in d["items"]:
        if it[0] == "l":
            pts.append((it[1].x, it[1].y)); pts.append((it[2].x, it[2].y))
        elif it[0] == "c":
            pts.append((it[1].x, it[1].y)); pts.append((it[4].x, it[4].y))
    if not pts:
        continue
    # unique consecutive
    u = [pts[0]]
    for p in pts[1:]:
        if abs(p[0] - u[-1][0]) > 1e-6 or abs(p[1] - u[-1][1]) > 1e-6:
            u.append(p)
    ip = panel_of(u[0][0])
    if ip is None:
        continue
    x0, x1, a, b0 = panels[ip]
    for (x, y) in u:
        rows.append((ip, names[col], round(d["width"], 2), d.get("dashes"), a * x + b0 + 0.5, 10 ** (ay * y + by), x, y))
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["panel", "series", "linewidth", "dashes", "t0_M", "amplitude", "x_pdf", "y_pdf"])
    w.writerows(rows)
print("wrote", len(rows), "points to", out)
import collections
c = collections.Counter((r[0], r[1], r[2], r[3]) for r in rows)
for k, v in sorted(c.items()):
    sel = [r for r in rows if (r[0], r[1], r[2], r[3]) == k]
    t = np.array([r[4] for r in sel]); amp = np.array([r[5] for r in sel])
    print(k, v, "t0 %.1f..%.1f" % (t.min(), t.max()), "amp median %.4g min %.4g max %.4g" % (np.median(amp), amp.min(), amp.max()))
