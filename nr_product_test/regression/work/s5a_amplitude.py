'S5a (Q3): amplitude-dependent coefficients.\nSecond order (control): h44 model ab+ot (N4 = 5) plus a column |h22|^2 h22^2 -> zeta4 = coefficient/R44_00 and the R44 that goes with it.\nThird order: h66 models ot3, ad+ot3 (N6 = 4, 5) plus a column |h22|^2 h22^3 -> zeta = coefficient/Z66 (same fit) and Z66/theory.\n(The third-order zeta is degenerate with the couplings of the higher overtone products: both decay as exp(-5 gamma0 t).)'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403
fz = lambda x: f"{x.real:+.3f}{x.imag:+.3f}i"
for name in sys.argv[1:]:
    S = Sim(name); P = Parents(S); zt = z66_theory(S.chi); h22 = S.h(2, 2)
    print(f"== {name} chi_f {S.chi:.4f}")
    for N4 in (4, 5):
        row = []
        for t0 in (4, 6, 8, 10, 12, 14, 16):
            cols = cols44(S, P, N4, "ab+ot"); cols = cols[:-1] + [abs(h22) ** 2 * h22 ** 2, cols[-1]]
            c, rms = lsq(S.h(4, 4), S.mask(t0), cols)
            row.append(f"t0={t0}: zeta4 {fz(c[-2]/c[-1])} R/R00 {abs(c[-1]/P.R00):.4f}")
        print(f"   h44 N4={N4}: " + " | ".join(row))
    for model in ("ot3", "ad+ot3"):
        for N6 in (4, 5):
            row = []
            for t0 in (6, 8, 10, 12, 14):
                cols = cols66(S, P, N6, model); cols = cols[:-1] + [abs(h22) ** 2 * h22 ** 3, cols[-1]]
                c, rms = lsq(S.h(6, 6), S.mask(t0), cols)
                row.append(f"t0={t0}: zeta {fz(c[-2]/c[-1])} Z/th {abs(c[-1]/zt):.3f},{np.degrees(np.angle(c[-1]/zt)):+.1f}")
            print(f"   h66 {model:7s} N6={N6}: " + " | ".join(row))
