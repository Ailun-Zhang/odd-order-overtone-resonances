"""S11b: specificity of the (7,6,1) column in L66-0 (Q = theory): replace it by a tone at w761 + dw and compare the 21-fit spread.
Usage: python -B s11b_placebo.py <sim>
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from s11_lin66 import *  # noqa: F401,F403
S = Sim(sys.argv[1]); y, Tq, T3, Q00 = setup(S); zt = z66_theory(S.chi); e = S.e; t0s = list(range(8, 21, 2))
print(f"== {sys.argv[1]}: L66-0 with the second (7,6) column at w761 + dw (w761 = {S.W[(7,6,1)]:.3f}); also (8,6,0) added")
for lab, extra in [(f"dw = {dw:+.2f}{'' if abs(di) < 1e-9 else f' {di:+.2f}i'}", [e(S.W[(7, 6, 1)] + dw + 1j * di)]) for dw, di in ((0, 0), (-0.2, 0), (-0.1, 0), (0.1, 0), (0.2, 0), (0, 0.08), (0, -0.08))] + [("(7,6,1) + (8,6,0)", [e((7, 6, 1)), e((8, 6, 0))])]:
    v = []; rr = []
    for N6 in (3, 4, 5):
        lin = [e((6, 6, n)) for n in range(N6 + 1)] + [e((7, 6, 0))] + extra + [S.one]
        for t0 in t0s:
            c, rms = lsq(y - Q00 * Tq, S.mask(t0), lin + [T3]); v.append(c[-1] / zt); rr.append(rms)
    v = np.array(v); md = complex(np.median(v.real), np.median(v.imag)); lo, hi = np.percentile(abs(v), [16, 84]); pl, ph = np.percentile(ang(v), [16, 84])
    print(f"   {lab:22s}: median {abs(md):.3f}, {ang(md):+.2f}; 68% {lo:.3f}-{hi:.3f} ({100*(hi-lo)/2:.1f}%), {pl:+.1f}..{ph:+.1f} ({(ph-pl)/2:.1f} deg); mean rms {np.mean(rr):.1e}")
