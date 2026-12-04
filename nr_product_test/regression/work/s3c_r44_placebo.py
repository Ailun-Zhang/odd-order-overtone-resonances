'S3c: is the improvement of the R44 control specific to the (3,2,0) parent?  Replace the extra column h22 x b(t) by\nh22 x exp(-i w_x tau) with w_x = w320 + dw (placebo frequencies) and compare, for N4 = 5 and 4, t0 = 8..24:\nmean |R/R00|, scatter, rms of the fit (t0 = 12).  Also: pure tone at w320 (no (3,2,1) part), and b(t) from h32 (both tones).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403

sims = sys.argv[1:] or ["0001", "0002", "0003", "0004"]
T0 = list(range(8, 25, 2))
for name in sims:
    S = Sim(name); P = Parents(S); h22, h44 = S.h(2, 2), S.h(4, 4)
    tm = h22 ** 2 + P.eps01 * P.E01 + P.eps11 * P.E11
    print(f"== {name} chi_f {S.chi:.4f}   columns: extra | N4=5: mean |R/R00|, scatter, phase, rms(t0=12) | N4=4: same")
    cases = [("none", None), ("h22 b(t)", h22 * P.b), ("h22 e320", h22 * S.e((3, 2, 0)))]
    for dw in (-0.3, -0.15, +0.15, +0.3, 0.0 - 0.08j, 0.0 + 0.05j):
        cases.append((f"h22 e(w320{dw:+.2f})", h22 * S.e(S.W[(3, 2, 0)] + dw)))
    cases.append(("h22 e420", h22 * S.e((4, 2, 0))))
    for lab, ex in cases:
        out = []
        for N4 in (5, 4):
            lin = [S.e((4, 4, n)) for n in range(N4 + 1)] + [S.e((5, 4, 0))]
            r = []; rr = None
            for t0 in T0:
                c, rms = lsq(h44, S.mask(t0), lin + ([ex] if ex is not None else []) + [tm]); r.append(c[-1] / P.R00)
                if t0 == 12:
                    rr = rms
            r = np.array(r); out.append(f"{abs(r.mean()):.4f} +- {np.std(abs(r)):.4f}, {np.degrees(np.angle(r.mean())):+.2f} deg, rms {rr:.1e}")
        print(f"   {lab:22s} | " + " | ".join(out))
