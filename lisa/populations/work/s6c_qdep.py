"populations S6c: mass-ratio (and spin) dependence of the (6,6) content, from harmonic_content's superrest all-mode files."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from family import ROOT  # noqa: E402
sys.path.insert(0, str((_RELEASE_ROOT / 'overtone_fits/calibration') / "work"))
from common import Whitener  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
W43 = (_RELEASE_ROOT / 'nr_product_test/harmonic_content') / "work"
SIMS = [("0305 (q=1.22, spins 0.33/-0.44)", "sr0305_Lev6_R0267.npz", 1.22),
        ("ExtCCE 0001 (q=1, nonspinning)", "sr_extcce_0001_Lev5_R0292.npz", 1.0),
        ("ExtCCE 0006 (q=1, spins +0.4/-0.4)", "sr_extcce_0006_Lev5_R0273.npz", 1.0),
        ("ExtCCE 0002 (q=1, spins 0.2/0.2)", "sr_extcce_0002_Lev5_R0261.npz", 1.0),
        ("ExtCCE 0004 (q=1, spins 0.6/0.6)", "sr_extcce_0004_Lev5_R0236.npz", 1.0),
        ("ExtCCE 0010 (q=4, nonspinning)", "sr_extcce_0010_Lev5_R0235.npz", 4.0)]
ZCHI = [(0.0, 0.0403443 - 0.0065340j), (0.4716, 0.0372919 - 0.0032857j), (0.692085, 0.0334905 - 0.0019453j),
        (0.7464, 0.0321721 - 0.0017011j), (0.8038, 0.0305430 - 0.0015061j), (0.8578, 0.0287138 - 0.0014009j)]


def z66(chi):
    xs = np.array([c for c, _ in ZCHI])
    mag = np.interp(chi, xs, [abs(z) for _, z in ZCHI])
    ph = np.angle(ZCHI[int(np.argmin(abs(xs - chi)))][1])
    return mag * np.exp(1j * ph)


out = {}
whs = {M: (Whitener("LISA", mass=M, t0=3.0, step=0.05, length=65536)) for M in (1e6, 1e7)}
print(" simulation                              chi_f   |  white: h66/h22  cub/h22  q44/h22  q33/h22 | LISA1e6 h66/h22 cub/h22 |"
      " LISA1e7 h66/h22 cub/h22 | ||h22|| (white)")
for name, fn, q in SIMS:
    z = np.load(W43 / fn)
    t, mf, chi = z["t"], float(z["mf"]), float(z["chi"])
    md = lambda l, m: z["modes"][:, l * (l + 1) + m] / mf
    h22, h66, h44, h33 = md(2, 2), md(6, 6), md(4, 4), md(3, 3)
    cub = z66(chi) * h22 ** 3
    msk = (t >= 3) & (t <= 60)
    dt = np.gradient(t)
    nw = lambda y: np.sqrt(np.sum(abs(y[msk]) ** 2 * dt[msk]))
    res = dict(chi=chi, q=q, n22=nw(h22), r66=nw(h66) / nw(h22), rcub=nw(cub) / nw(h22), r44=nw(h22 * h44) / nw(h22),
               gaps=nw(h33 ** 2) / nw(h22))
    for M, wh in whs.items():
        f = lambda y: np.linalg.norm(wh(np.interp(wh.t, t, y.real) + 1j * np.interp(wh.t, t, y.imag)))
        res[f"r66_{M:.0e}"] = f(h66) / f(h22)
        res[f"rcub_{M:.0e}"] = f(cub) / f(h22)
    out[name] = res
    print(f" {name:38s} {chi:.4f} | {res['r66']:.4f}  {res['rcub']:.4f}  {res['r44']:.4f}  {res['gaps']:.4f} |"
          f" {res['r66_1e+06']:.4f} {res['rcub_1e+06']:.4f} | {res['r66_1e+07']:.4f} {res['rcub_1e+07']:.4f} | {res['n22']:.4f}")
ref = out[SIMS[0][0]]
print("\nscale factors relative to 0305 (g_rho = ||h22|| ratio; g_a, g_c for white / LISA 1e6 / LISA 1e7):")
for name, _, q in SIMS:
    r = out[name]
    print(f" {name:38s} g_rho {r['n22']/ref['n22']:.3f} | g_a {r['r66']/ref['r66']:.2f} / {r['r66_1e+06']/ref['r66_1e+06']:.2f} /"
          f" {r['r66_1e+07']/ref['r66_1e+07']:.2f} | g_c {r['rcub']/ref['rcub']:.2f} / {r['rcub_1e+06']/ref['rcub_1e+06']:.2f} /"
          f" {r['rcub_1e+07']/ref['rcub_1e+07']:.2f}")
import csv
fields = list(next(iter(out.values())))
with (Path(__file__).resolve().parents[1] / "data/mass_ratio_scaling.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["simulation", *fields])
    for name, row in out.items():
        writer.writerow([name, *[row[k] for k in fields]])
