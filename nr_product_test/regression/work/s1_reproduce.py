'S1 reproduce.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from common import *  # noqa: F401,F403
from scipy.optimize import least_squares

REC = {"0001": (0.0349, -1.3), "0005": (0.0350, -1.1), "0006": (0.0353, -0.7), "0007": (0.0357, 0.1), "0305": (0.0355, -0.5),
       "0002": (0.0334, 0.2), "0003": (0.0315, 0.1), "0004": (0.0297, 1.2)}


def z66_fit(S, t0, N6, T=70.0, r44=None, N4=None):
    msk = S.mask(t0, T); h22, h44, h66, h33 = S.h(2, 2), S.h(4, 4), S.h(6, 6), S.h(3, 3)
    N4 = min(N6, 3) if N4 is None else N4
    R44s = lsq(h44, msk, [S.e((4, 4, n)) for n in range(N4 + 1)] + [S.e((5, 4, 0)), h22 ** 2])[0][-1]
    quad = h22 * h44 + (RHO33 * h33 ** 2 if S.odd else 0)
    c, rms = lsq(h66, msk, [S.e((6, 6, n)) for n in range(N6 + 1)] + [S.e((7, 6, 0)), S.one, quad, h22 ** 3])
    return dict(same=c[-1] + c[-2] * R44s, th=None if r44 is None else c[-1] + c[-2] * r44, Q=c[-2], c=c[-1], R44s=R44s, rms=rms)


if __name__ == "__main__":
    print("simulation  chi_f     M_f       |h22|pk  free late tone of h22 (t in [40,90]) vs w220      R44 theory (KMY | second_order)")
    for name in ORDER:
        S = Sim(name)
        # units check: free damped tone + (3,2,0) fixed, fitted on [40, 90] M_i
        msk = (S.t >= 40) & (S.t <= 90); y = S.h(2, 2)[msk]; tau = S.tau[msk]

        def resid(p):
            w = complex(p[0], p[1]); X = np.column_stack([np.exp(-1j * w * tau), np.exp(-1j * S.W[(3, 2, 0)] * tau)])
            c, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ c
            return np.concatenate([r.real, r.imag])
        w0 = S.W[(2, 2, 0)]; sol = least_squares(resid, [w0.real * 1.01, w0.imag * 0.99], xtol=1e-14, ftol=1e-14)
        wf = complex(*sol.x)
        second_order = R44_00_R38.get(min(R44_00_R38, key=lambda c: abs(c - S.chi))) if min(abs(c - S.chi) for c in R44_00_R38) < 2e-4 else None
        print(f"{name}  {S.chi:.6f}  {S.mf:.6f}  {abs(S.h(2,2)).max():.4f}   {wf.real:.5f}{wf.imag:+.5f}i vs {w0.real:.5f}{w0.imag:+.5f}i (rel {abs(wf-w0)/abs(w0):.1e})"
              f"   {fmt5(r44_kmy(S.chi))} | {fmt5(second_order) if second_order is not None else '-'}")
    print()
    print("Z66 (N6 = 3, same-t0 R44, T = 70): window mean | recorded | theory Z66_000 | ratio, dphase   [same window, theory R44 (KMY)] [N6 = 2 same]")
    for name in ORDER:
        S = Sim(name); a, b = S.window; rth = r44_kmy(S.chi); zt = z66_theory(S.chi)
        t0s = list(range(a, b + 1, 2))
        F3 = [z66_fit(S, t0, 3, r44=rth) for t0 in t0s]; F2 = [z66_fit(S, t0, 2, r44=rth) for t0 in t0s]
        zs = np.mean([f["same"] for f in F3]); zth = np.mean([f["th"] for f in F3]); z2 = np.mean([f["same"] for f in F2]); z2t = np.mean([f["th"] for f in F2])
        rec = REC[name]
        print(f"{name} chi {S.chi:.4f} t0 {a}-{b}: {fmt(zs)} | rec {rec[0]:.4f}@{rec[1]:+5.1f} | th {fmt5(zt)} | {abs(zs)/abs(zt):.3f}, {np.degrees(np.angle(zs/zt)):+.1f} deg"
              f"   [thR44: {fmt(zth)} -> {abs(zth)/abs(zt):.3f}, {np.degrees(np.angle(zth/zt)):+.1f}]  [N6=2 same: {fmt(z2)} -> {abs(z2)/abs(zt):.3f}; thR44 {fmt(z2t)} -> {abs(z2t)/abs(zt):.3f}, {np.degrees(np.angle(z2t/zt)):+.1f}]")
        print("        t0: " + "  ".join(f"{t0}: {fmt(f['same'])} R44s/th {abs(f['R44s'])/abs(rth):.3f} Q {abs(f['Q']):.3f}@{np.degrees(np.angle(f['Q'])):+.1f} rms {f['rms']:.1e}" for t0, f in zip(t0s, F3)))
    # 0305 as harmonic_content did (T = 80, R44 same with N4 = 3 and theory pooled, t0 = 8..14)
    S = Sim("0305"); rth = r44_kmy(S.chi)
    v = []
    for t0 in (8, 10, 12, 14):
        f = z66_fit(S, t0, 3, T=80.0, r44=rth, N4=3); v += [f["same"], f["th"]]
    v = np.array(v); print(f"0305 as harmonic_content (T = 80, same and theory R44 pooled, t0 = 8-14): {fmt(v.mean())}  scatter {np.std(abs(v)):.4f}  (recorded 0.0355 +- 0.0021 @ -0.5)")
