"""Does the product regression also isolate the MIXED cubic term in the (2,2) harmonic of SXS:BBH:0305?
   h22 = sum_n<=N A_n exp(-i w_22n tau) + (3,2,0),(3,2,1) mixing + z_eff |h22|^2 h22
Expected to fail (the template is degenerate with the free overtones and the couplings are not common across channels);
run as a control. KY: z = 0.2336+0.0653i; ours (ratio-scaled) 0.4326+0.1019i. Usage: python fit22_td.py
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path
import numpy as np
WORK = Path(__file__).resolve().parent
z = np.load(WORK / "sr0305_Lev6_R0267.npz"); mf = float(z["mf"]); t = z["t"]; tau = t / mf
h22 = z["modes"][:, 8] / mf
ACQUISITION_DIR = (_RELEASE_ROOT / 'nr_product_test/acquisition') / "data" / "qnm_0305_injection.csv"
rows = list(csv.DictReader(open(ACQUISITION_DIR)))
print("columns of acquisition qnm table:", list(rows[0].keys()))
W22 = [complex(float(r[[k for k in r if 're' in k.lower()][0]]), float(r[[k for k in r if 'im' in k.lower()][0]])) for r in rows][:8]
W = {}
for r in csv.DictReader(open(WORK / "qnm_harmonic_content.csv")):
    if abs(float(r["chi"]) - 0.692085) < 1e-9:
        W[(int(r["l"]), int(r["m"]), int(r["n"]))] = complex(float(r["Re"]), float(r["Im"]))
e = lambda w: np.exp(-1j * w * tau)
tpl = abs(h22) ** 2 * h22
def fit(msk, cols):
    X = np.column_stack(cols)[msk]; s = np.linalg.norm(X, axis=0)
    c, *_ = np.linalg.lstsq(X / s, h22[msk], rcond=None)
    return c / s, np.sqrt(np.mean(abs(h22[msk] - (X / s) @ c) ** 2)), np.linalg.cond(X / s)
print("  N   t0    rms(no cubic)  rms(with)   cond      z_eff (re, im)        |z|     arg")
for N in (2, 3, 4, 5, 6, 7):
    for t0 in (0, 3, 6, 10, 15):
        msk = (t >= t0) & (t <= 80)
        base = [e(W22[n]) for n in range(N + 1)] + [e(W[(3, 2, 0)]), e(W[(3, 2, 1)])]
        _, r0, _ = fit(msk, base)
        c, r1, cond = fit(msk, base + [tpl])
        print(f"  {N}  {t0:3d}    {r0:.2e}      {r1:.2e}  {cond:9.1e}   {c[-1].real:+.4f} {c[-1].imag:+.4f}   {abs(c[-1]):.4f}  {np.degrees(np.angle(c[-1])):6.1f}")
