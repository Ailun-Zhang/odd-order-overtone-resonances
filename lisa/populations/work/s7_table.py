'populations S7: table of the resonant-drive rates per population model (data/s7_pop_{central,PESS,OPT}.log) -> data/s7_drive_rates_table.txt'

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
pat = re.compile(r"^\[(?P<lab>[^\]]+)_(?P<v>central|PESS|OPT)\] (?P<what>.{40}): 1 sigma (?P<a>[\d.e+-]+)/yr \(q<=1.5 "
                 r"(?P<aq>[\d.e+-]+)\); 3 sigma (?P<b>[\d.e+-]+)/yr \(q<=1.5 (?P<bq>[\d.e+-]+)\)")
pr = re.compile(r"^\[(?P<lab>[^\]]+)_central\] TSCALE.*merger rate (?P<R>[\d.e+-]+)/yr")
res, rate = {}, {}
for v in ("central", "PESS", "OPT"):
    p = D / f"s7_pop_{v}.log"
    if not p.exists():
        continue
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        m = pat.match(line)
        if m:
            key = m["what"].strip().split(",")[0] + ("" if "n32=4" in m["what"] or "h22" in m["what"] or "family" in m["what"] else "")
            crit = ("D4" if m["what"].startswith("00c0 drive, two polarizations") else "D3" if m["what"].startswith("00c0 drive, n32=3")
                    else "F4" if m["what"].startswith("family") else "H")
            res[(m["lab"], v, crit)] = {k: float(m[k]) for k in ("a", "aq", "b", "bq")}
        m2 = pr.match(line)
        if m2:
            rate[m2["lab"]] = float(m2["R"])
MODELS = [("HSnodB20noSN", "B+20 heavy seeds, no delays, no SN"), ("HSnodB20SN", "B+20 heavy seeds, no delays, SN"),
          ("HS-nod-SN-high-accr", "B+23 heavy seeds, no delays, high accr."), ("Q3nod_K16", "K+16 Q3, no delays"),
          ("Q3d_K16", "K+16 Q3, delays"), ("popIII_K16", "K+16 popIII (light), delays"),
          ("LSnodB20noSN", "B+20 light seeds, no delays, no SN"), ("LSnodB20SN", "B+20 light seeds, no delays, SN")]
CRIT = [("D4", "00c0 drive, both polarizations, (3,2) tower n32=4"), ("D3", "00c0 drive, shallower model n32=3"),
        ("F4", "family kappa (six channels), n32=4"), ("H", "h22-only two-mode drive in isolation (threshold 516)")]
out = ["populations S7: LISA events per yr in which the resonant drive is measured at 1 sigma / 3 sigma (event by event, public",
       "catalogs, isotropic orientation, exact A/E response, chi* direct coupling; central [pessimistic x1.2 thresholds -",
       "optimistic x0.85]; 'q<=1.5' = comparable masses only; drive fraction scaled as eta^2 for other mass ratios).", ""]
for crit, desc in CRIT:
    out.append(f"== {crit}: {desc}")
    out.append(f"   {'model':42s} {'mergers/yr':>10s} | {'1 sigma, all q':>28s} | {'1 sigma, q<=1.5':>28s} | {'3 sigma, all q':>28s}")
    for lab, d in MODELS:
        c = res.get((lab, "central", crit))
        if not c:
            continue
        p_ = res.get((lab, "PESS", crit), {})
        o_ = res.get((lab, "OPT", crit), {})
        f = lambda k: f"{c[k]:.3g} [{p_.get(k, float('nan')):.2g}-{o_.get(k, float('nan')):.2g}]"
        out.append(f"   {d:42s} {rate.get(lab, float('nan')):10.4g} | {f('a'):>28s} | {f('aq'):>28s} | {f('b'):>28s}")
txt = "\n".join(out)
(D / "s7_drive_rates_table.txt").write_text(txt + "\n", encoding="utf-8")
print(txt)
