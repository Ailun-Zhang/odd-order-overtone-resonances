'Normalized single-helicity (2,2,n) parents at a given spin, exactly as scoping t_kerr_final.py did at chi* (n = 0, 1):\nQNM by Leaver CF, cU, cB from t_chi0.normalize (unit spherical (2,2) strain of U+ in H-, of B+ in H+), plus the scoping checks:\n|cU - cB|, spheroidal identity b_l(+2) = (-1)^l b_l(-2), K4 = W4[U+]/(rho^4 R_-2 S_-2) constant over r, single helicity\n(W4[B+]/W4p[B+], W4p[U+]/W4[U+]), linearized Ricci residual of U+, B+, Leaver CF residual at w.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import json
import numpy as np
import modes as M
import kerr_np as KN
import parents as PA
from t_chi0 import normalize


def berti_guess(chi, n):
    """Berti-Cardoso-Will fits for (2,2,n) (n = 0, 1) as fsolve starting points."""
    f, q = [((1.5251, -1.1568, 0.1292), (0.7000, 1.4187, -0.4990)),
            ((1.3673, -1.0260, 0.1628), (0.1000, 0.5436, -0.4731))][n]
    wr = f[0] + f[1] * (1 - chi) ** f[2]
    Q = q[0] + q[1] * (1 - chi) ** q[2]
    return wr - 1j * wr / (2 * Q)


def main():
    chi = float(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else None
    res = {}
    for nov in (0, 1):
        g = berti_guess(chi, nov)
        w, A, ls, b = M.qnm(chi, 2, 2, nov, -2, g)
        cf = M.radial_cf_overtone(w, chi, -2, 2, A, nov)
        md = PA.Mode(chi, w)
        K4, K4p = normalize(md, chi)
        bm, bp = md.bm, md.bp
        sym = max(abs(bp[k] - (-1) ** int(l) * bm[k]) for k, l in enumerate(md.lsm))
        # K4 constancy, single helicity, Ricci residual at several real radii
        k4s, hel, ric = [], [], []
        for r0, th0 in [(2.3, 0.7), (3.7, 1.3), (6.5, 2.2), (11.0, 1.0)]:
            K = KN.Kerr(chi, r0, th0, 4)
            U = PA.weyl(K, md.Uplus(K), md.w, md.m)
            B = PA.weyl(K, md.Bplus(K), md.w, md.m)
            k4s.append(U["W4"] / md.teuk4(K).val)
            hel.append(max(abs(B["W4"] / B["W4p"]), abs(U["W4p"] / U["W4"])))
            ric.append(max(U["ricci"], B["ricci"]))
        k4s = np.array(k4s)
        print("chi=%.6f n=%d: w=%.13f%+.13fi (Berti-fit guess %.4f%+.4fi), |CF|=%.1e; cU=%.13f%+.13fi cB=%.13f%+.13fi "
              "|cU-cB|=%.1e; spheroidal identity %.1e; K4 spread %.1e (K4=%.6f%+.6fi); helicity %.1e; Ricci %.1e" % (
                  chi, nov, w.real, w.imag, g.real, g.imag, abs(cf), md.cU.real, md.cU.imag, md.cB.real, md.cB.imag,
                  abs(md.cU - md.cB), sym, np.abs(k4s - k4s[0]).max() / abs(k4s[0]), K4.real, K4.imag, max(hel),
                  max(ric)), flush=True)
        res[nov] = dict(w=[w.real, w.imag], A_m2=[A.real, A.imag], cU=[md.cU.real, md.cU.imag], cB=[md.cB.real, md.cB.imag],
                        K4=[K4.real, K4.imag], sum_an=[md.sum_m.real, md.sum_m.imag],
                        b_m2=[[float(l), x.real, x.imag] for l, x in zip(md.lsm, bm)],
                        checks=dict(cf=abs(cf), cU_minus_cB=abs(md.cU - md.cB), spheroidal_identity=sym,
                                    K4_spread=float(np.abs(k4s - k4s[0]).max() / abs(k4s[0])), helicity=float(max(hel)),
                                    ricci=float(max(ric))))
    from pathlib import Path
    path = out or Path(PA.__file__).resolve().parents[1] / "data" / ("parents_chi%.4f.json" % chi)
    json.dump({str(k): v for k, v in res.items()}, open(path, "w"), indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
