'S3a (second-order control): does a product with another linear parent explain the start-time oscillation of R44?\nModels for h44 on [t0, 70] M_i:\n  base : (4,4,n<=N4) + (5,4,0) + R h22^2                                   (harmonic_content/calibration, unchanged)\n  +ab  : base + P h22 exp(-i w320 tau)        product (2,2,n) x (3,2,0) with a free coupling\n  free : base + one free damped tone (frequency fitted, started at w220 + w320 and at two other guesses)\nPrints R/R_theory (modulus, phase difference) against t0 and the fitted free frequency.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from common import *  # noqa: F401,F403
from scipy.optimize import least_squares

for name in sys.argv[1:]:
    S = Sim(name); rth = R44_00_R38.get(round(S.chi, 4), None)
    rth = next((v for c, v in R44_00_R38.items() if abs(c - S.chi) < 2e-4), None)
    tag = "second_order" if rth is not None else "KMY x 0.9990"
    if rth is None:
        rth = r44_kmy(S.chi) * 0.9990
    h22, h44 = S.h(2, 2), S.h(4, 4)
    wab = S.W[(2, 2, 0)] + S.W[(3, 2, 0)]
    t0s = list(range(4, 41, 2))
    print(f"== {name} chi_f {S.chi:.4f}: R44 theory ({tag}) {fmt5(rth)};  w220 + w320 = {wab:.4f}")
    print("   t0 =            " + " ".join(f"{x:>11d}" for x in t0s))
    for N4 in (2, 3, 4, 5):
        rows = {"base": [], "+ab": [], "P": []}
        for t0 in t0s:
            lin = [S.e((4, 4, n)) for n in range(N4 + 1)] + [S.e((5, 4, 0))]
            c, rms = lsq(h44, S.mask(t0), lin + [h22 ** 2])
            rows["base"].append(f"{abs(c[-1])/abs(rth):.3f},{np.degrees(np.angle(c[-1]/rth)):+5.1f}")
            c, rms = lsq(h44, S.mask(t0), lin + [h22 * S.e((3, 2, 0)), h22 ** 2])
            rows["+ab"].append(f"{abs(c[-1])/abs(rth):.3f},{np.degrees(np.angle(c[-1]/rth)):+5.1f}")
            rows["P"].append(f"{abs(c[-2]):.4f},{np.degrees(np.angle(c[-2])):+5.0f}")
        for k, v in rows.items():
            print(f"   N4={N4} {k:5s}:   " + " ".join(f"{x:>11s}" for x in v))
    # free-frequency extra tone
    print("   free extra tone in h44 (N4 = 3): t0, start guess -> fitted frequency, R/R_th")
    for t0 in (8, 12, 16, 20):
        msk = S.mask(t0); y = h44[msk]; tau = S.tau[msk]
        base = np.column_stack([S.e((4, 4, n))[msk] for n in range(4)] + [S.e((5, 4, 0))[msk], (h22 ** 2)[msk]])
        for g in (wab, wab + 0.08 - 0.03j, wab - 0.08 + 0.04j):
            def resid(p):
                X = np.column_stack([base, np.exp(-1j * complex(p[0], p[1]) * tau)]); s = np.linalg.norm(X, axis=0)
                c, *_ = np.linalg.lstsq(X / s, y, rcond=None); r = y - (X / s) @ c
                return np.concatenate([r.real, r.imag])
            sol = least_squares(resid, [g.real, g.imag], xtol=1e-12, ftol=1e-14, x_scale=0.05)
            w = complex(*sol.x)
            X = np.column_stack([base, np.exp(-1j * w * tau)]); s = np.linalg.norm(X, axis=0)
            c, *_ = np.linalg.lstsq(X / s, y, rcond=None); c = c / s
            print(f"      t0={t0:2d}  guess {g:.3f} -> w = {w:.4f}   R/R_th {abs(c[-2])/abs(rth):.3f},{np.degrees(np.angle(c[-2]/rth)):+5.1f}   rms {np.sqrt(np.mean(sol.fun**2)*2):.1e}")
