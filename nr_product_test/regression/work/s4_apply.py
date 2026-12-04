"""Six-fit control for the coefficient of the cubic product in h66.

The ad+aab+ot3 model uses the overtone-corrected linear part of h44. With
T = 70, it averages the complex estimates for N6 = 4 at t0 = 10, 12, 14
and N6 = 5 at t0 = 8, 10, 12. The fit uncertainty is the scatter across
these six windows. The numerical uncertainty is the largest shift across
the two waveform variants. The comparison uses a free quadratic coefficient.

Usage: python -B s4_apply.py [sims...]"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import json, sys
from reg import *  # noqa: F401,F403

FROZEN = [(4, 10), (4, 12), (4, 14), (5, 8), (5, 10), (5, 12)]
MODEL = "ad+aab+ot3"
S_MODEL = {"0001": (0.0136, 0.0097, 0.54), "0004": (0.0115, 0.0082, 0.46)}     # synthetic rms: total, modulus, phase deg


def frozen(S, P, model=MODEL):
    return np.array([fit66(S, P, t0, N6, model)[0][-1] for (N6, t0) in FROZEN])


def recorded(S, P):
    """Free-quadratic comparison estimator: N6 = 3, same-t0 R44 (N4 = 3), mean over the simulation's start-time window."""
    a, b = S.window; h22, h44, h66, h33 = S.h(2, 2), S.h(4, 4), S.h(6, 6), S.h(3, 3); v = []
    for t0 in range(a, b + 1, 2):
        msk = S.mask(t0)
        R44s = lsq(h44, msk, [S.e((4, 4, n)) for n in range(4)] + [S.e((5, 4, 0)), h22 ** 2])[0][-1]
        c, _ = lsq(h66, msk, [S.e((6, 6, n)) for n in range(4)] + [S.e((7, 6, 0)), S.one, h22 * h44 + (RHO33 * h33 ** 2 if S.odd else 0), h22 ** 3])
        v.append(c[-1] + c[-2] * R44s)
    return np.mean(v)


if __name__ == "__main__":
    sims = sys.argv[1:] or ORDER; out = {}
    print("sim   chi_f    theory Z66_000     | recorded: Z, ratio, dphase | six-fit control: Z, ratio, dphase | s_fit (mod %, deg) | s_num % | six fits (ratio,dphase)")
    for name in sims:
        S = Sim(name); P = Parents(S); zt = z66_theory(S.chi)
        z6 = frozen(S, P); z = z6.mean(); zr = recorded(S, P)
        zv = [frozen(V, Parents(V)).mean() for V in (Sim(name, variant=0), Sim(name, variant=1))]
        s_num = max(abs(x - z) for x in zv) / abs(z)
        s_fit_mod = np.std(abs(z6)) / abs(z); s_fit_ph = np.std(np.degrees(np.angle(z6 / z)))
        out[name] = dict(chi=S.chi, theory=[zt.real, zt.imag], recorded=[zr.real, zr.imag], frozen=[z.real, z.imag],
                         six=[[x.real, x.imag] for x in z6], variants=[[x.real, x.imag] for x in zv], s_fit_mod=s_fit_mod, s_fit_ph_deg=s_fit_ph,
                         s_fit_complex=float(np.sqrt(np.mean(abs(z6 - z) ** 2)) / abs(z)), s_num=s_num, eps001=[eps001(S.chi).real, eps001(S.chi).imag])
        print(f"{name}  {S.chi:.4f}  {fmt5(zt)} | {fmt(zr)} {abs(zr)/abs(zt):.3f} {np.degrees(np.angle(zr/zt)):+.1f} | {fmt5(z)} {abs(z)/abs(zt):.3f} {np.degrees(np.angle(z/zt)):+.2f}"
              f" | {100*s_fit_mod:.2f}, {s_fit_ph:.2f} | {100*s_num:.2f} | " + " ".join(f"{abs(x)/abs(zt):.3f},{np.degrees(np.angle(x/zt)):+.1f}" for x in z6))
    (WORK / "s4_apply.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
