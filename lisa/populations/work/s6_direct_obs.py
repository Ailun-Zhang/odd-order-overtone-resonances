"populations S6: 00c0 observables with mixed's direct Z00c0 at chi* (via family.direct_values) vs the SM's z_ratio / z_fixed / z_KY."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from family import direct_values, channels, ROOT
sys.path.insert(0, str((_RELEASE_ROOT / 'overtone_fits/calibration') / "work"))
from common import Z_CASES, drive_from_z, W
sys.stdout.reconfigure(encoding="utf-8")
dv = direct_values()
zd = dv["Z00c0"]
print("direct values:", dv)
for name, z in [("direct", zd), ("ratio", Z_CASES["ratio"]), ("fixed", Z_CASES["fixed"]), ("KY", Z_CASES["KY"])]:
    o = drive_from_z(z)
    print(f"[{name:6s}] z = {z.real:.6f}{z.imag:+.6f}i |z| = {abs(z):.5f}; K = {o['K'].real:.8f}{o['K'].imag:+.8f}i |K| = {abs(o['K']):.4e};"
          f" |C/B| = {abs(o['CB']):.4f}; iK/B_d = {o['shift'].real:.8f}{o['shift'].imag:+.8f}i -> {100*o['dfreq']:+.3f}% freq,"
          f" {100*o['dgamma']:+.3f}% damping; thresholds x |z_ratio|/|z| = {abs(Z_CASES['ratio'])/abs(z):.4f}")
c = channels("ratio", "split", dv)["00c0"]
cr = channels("ratio", "split")["00c0"]
print(f"pQ3 direct = {c['pQ3']:.5f} (KY {cr['pQ3']:.5f}); mu3_221 = {c['mu3']:.5f}; |Z32 - mu3 Z22| = "
      f"{abs(c['Z32'] - c['mu3'] * c['Z22']):.5f} (baseline {abs(cr['Z32'] - cr['mu3'] * cr['Z22']):.5f}); |X32| = {abs(c['X32']):.5f}")
