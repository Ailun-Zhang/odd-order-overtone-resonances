'populations S6d: rate table per population model from the event-by-event runs (data/s6b_population.log central values,\ndata/s6b_brackets.log variants _PESS = thresholds x1.2 and no unequal-mass boost of the whole harmonic, _OPT = thresholds\nx0.85). Writes data/s6_rates_table.txt.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parents[1] / "data"
pat = re.compile(r"^\[(?P<lab>[^\]]+)\] \(6,6\) per yr.*?a \(whole h66 SNR 5\) (?P<a>[\d.e+-]+) \[(?P<aq>[\d.e+-]+)\]; "
                 r"b \(NL part SNR 5\) (?P<b>[\d.e+-]+) \[(?P<bq>[\d.e+-]+)\]; c3 \(Z66 3 sigma, quad fixed\) "
                 r"(?P<c>[\d.e+-]+) \[(?P<cq>[\d.e+-]+)\]; q3 \(quad free\) (?P<q>[\d.e+-]+) \[(?P<qq>[\d.e+-]+)\]")
pat2 = re.compile(r"^\[(?P<lab>[^\]]+)\] rows (?P<n>\d+); total merger rate (?P<R>[\d.e+-]+)/yr; N\(rho_fo >= 1e3\) "
                  r"(?P<r3>[\d.e+-]+)/yr, N\(rho_fo >= 1e4\) (?P<r4>[\d.e+-]+)/yr.*= (?P<yi>[\d.e+-]+)")
res, meta = {}, {}
for fn in ("s6b_population.log", "s6b_brackets.log", "s6b_brackets_opt.log"):
    p = D / fn
    if not p.exists():
        continue
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pat.match(line)
        if m:
            res[m["lab"]] = {k: float(m[k]) for k in ("a", "aq", "b", "bq", "c", "cq", "q", "qq")}
        m2 = pat2.match(line)
        if m2:
            meta[m2["lab"]] = {k: float(m2[k]) for k in ("R", "r3", "r4", "yi")}
MODELS = [("HSnodB20noSN", "heavy seeds, no delays, no SN (B+20)"), ("HSnodB20SN", "heavy seeds, no delays, SN (B+20)"),
          ("HS-nod-SN-high-accr", "heavy seeds, no delays, SN, high accretion (B+23)"),
          ("Q3nod_K16", "heavy seeds Q3, no delays (K+16)"), ("Q3d_K16", "heavy seeds Q3, delays (K+16)"),
          ("popIII_K16", "light seeds popIII, delays (K+16)"), ("LSnodB20noSN", "light seeds, no delays, no SN (B+20)"),
          ("LSnodB20SN", "light seeds, no delays, SN (B+20)")]
lines = ["populations S6 LISA rates per yr for the (6,6) harmonic of near-equal-mass-like mergers (event by event, public catalogs).",
         "Columns: central [pessimistic - optimistic]; pessimistic = thresholds x1.2 and no unequal-mass boost of the whole",
         "harmonic; optimistic = thresholds x0.85. 'q<=2' = only mergers with mass ratio <= 2 (NR-calibrated, cubic content",
         "identifiable). Merger rate and N(rho_RD >= 1e3, ours: full NR from 3 M_i, face-on, sky-rms) for orientation.",
         f"{'model':52s} {'mergers/yr':>10s} {'N(rho>=1e3)':>11s} | {'a: h66 SNR 5':>22s} | {'a, q<=2':>20s} | "
         f"{'b: NL part SNR 5':>20s} | {'c3: Z66 3sig (quad fixed)':>25s} | {'c3, q<=2':>20s} | {'q3 (quad free)':>14s}"]


def fmt(lab, key):
    c = res.get(lab, {}).get(key)
    lo = res.get(lab + "_PESS", {}).get(key)
    hi = res.get(lab + "_OPT", {}).get(key)
    if c is None:
        return "n/a"
    s = f"{c:.3g}"
    if lo is not None and hi is not None:
        s += f" [{lo:.2g}-{hi:.2g}]"
    return s


for lab, desc in MODELS:
    m = meta.get(lab, {})
    lines.append(f"{desc:52s} {m.get('R', float('nan')):10.4g} {m.get('r3', float('nan')):11.3g} | {fmt(lab,'a'):>22s} | "
                 f"{fmt(lab,'aq'):>20s} | {fmt(lab,'b'):>20s} | {fmt(lab,'c'):>25s} | {fmt(lab,'cq'):>20s} | {fmt(lab,'q'):>14s}")
txt = "\n".join(lines)
(D / "s6_rates_table.txt").write_text(txt + "\n", encoding="utf-8")
print(txt)
