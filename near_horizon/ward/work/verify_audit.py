"""Check the quoted precisions, holdout solves, source limits and local links."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path
import re

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent


def rows(filename):
    with (WORK/filename).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    report = (ROOT/"README.md").read_text(encoding="utf-8-sig")
    for target in re.findall(r"\]\(([^)]+)\)",report):
        target = target.strip("<>")
        if not target.startswith("https://"):
            assert (ROOT/target).exists(),target
    freqs = rows("spectrum.csv")
    assert len(freqs)==12 and max(float(r['cutoff_change_s']) for r in freqs)<3.6e-15
    hp = [r for r in rows("precision_checks.csv") if int(r['nodes'])==40]
    assert len(hp)==6 and max(float(r['relative']) for r in hp)<9.e-25
    for x in (2,20):
        text = (WORK/f"precision_{x}_44.txt").read_text(encoding="utf-8-sig")
        assert text.count('*^-27')+text.count('*^-28')>=3
    part = rows("primary_particular.csv")[-1]
    assert int(part['degree'])==42 and float(part['heldout_relative'])<6.5e-12
    assert .036<float(part['heldout_no_NJ'])<.037
    src = rows("matched_checks.csv")
    for x,limit,tol in [(2.,-131.371549562,3e-6),(5.,-367.1903261,1.2e-4)]:
        points = [float(r['Phi_fixed_over_eps']) for r in src
                  if float(r['x'])==x and r['pole']=='one connection']
        val = (8*points[-1]-6*points[-2]+points[-3])/3
        assert abs(val-limit)<tol
    extra = rows("parent_radial.csv")
    err = [float(r['error']) for r in extra if float(r['xprime'])==2.]
    assert 7.9<err[0]/err[-1]<8.1
    slopes = rows("matching_log.csv")
    last = complex(slopes[-1]['interphase_log_slope'])
    assert abs(last-complex(-1.52,5.26))<.002
    for filename in ("work/precision_checks.csv","work/matched_checks.csv","README.md"):
        assert (ROOT/filename).stat().st_size>0
    print("Verified report links, 12 spectra, quadratures for both helicities, "
          "neutral holdout, two finite-Kerr extrapolations, parent ODE and log slope.")


if __name__ == '__main__':
    main()
