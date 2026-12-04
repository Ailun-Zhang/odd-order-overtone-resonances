"""Evaluate the Bondi mass and angular-momentum fluxes and the neutral second-order strain.
1. Flux side, per |A0|^2 e^{-2 gamma0 u}, reflection-symmetric parent (unit spherical (2,2) strain + mirror):
     dM = |w|^2 S/(16 pi gamma),  dJ = 2 Re(w) S/(16 pi gamma),  S = sum_l |b_l/b_2|^2 (spherical content of the
     (2,2,0) spheroidal strain, s=-2, c = chi w).  The mode alone (or the mirror alone) carries exactly half of each.
2. (2,0) strain of the neutral field, mean of the two lips, from the weyl1d L=2 strains: all four pairs vs the mode's
   self-conjugate pair alone (U+B-) vs the mirror's (B+U-).
3. Direct-read probe of the stored 2D fields: lim r h_ll (l=0) and lim r h_lm (l=1) at null infinity for each pair.
Usage: python -B bondi_witness.py chi w1dtag X_tag X_suffix"""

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
import metric2d as MD

SM_CHI0 = (0.032994992688, 0.167126089311)


def flux(chi, w):
    gam = -w.imag
    A, ls, b = M.spheroidal(-2, 2, 2, chi * w)
    ls = [int(x) for x in ls]
    b2 = b[ls.index(2)]
    S = float(np.sum(np.abs(np.array(b) / b2) ** 2))
    dM = abs(w) ** 2 * S / (16 * np.pi * gam)
    dJ = 2 * w.real * S / (16 * np.pi * gam)
    return S, dM, dJ, {l: abs(bl / b2) ** 2 for l, bl in zip(ls, b) if abs(bl / b2) > 1e-6}


def strains(w1dtag):
    out = {}
    d = np.load(MD.DATA / ("w1d_%s.npz" % w1dtag), allow_pickle=True)
    return d


def main():
    chi, w1dtag, xtag, xsuf = float(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else ""
    w = MD.get_mode(chi, 0).w
    S, dM, dJ, frac = flux(chi, w)
    print("chi = %g  w220 = %.10f%+.10fi" % (chi, w.real, w.imag))
    print("1. flux side (reflection-symmetric parent, per |A0|^2 e^{-2 gamma u}): S = %.10f  dM = %.12f  dJ = %.12f" % (S, dM, dJ))
    print("   spherical shares |b_l/b_2|^2: " + ", ".join("l=%d %.3e" % (l, v) for l, v in sorted(frac.items())))
    if chi == 0:
        print("   chi = 0 check vs SM: %.1e %.1e" % (abs(dM / SM_CHI0[0] - 1), abs(dJ / SM_CHI0[1] - 1)))
    print("   single self-conjugate pair (mode alone): dM/2 = %.12f, dJ/2 = %.12f" % (dM / 2, dJ / 2))
    # 3. direct-read probe
    print("3. stored 2D fields: lim r h_ll (l=0 part) and lim r h_lm (l=1 part) at null infinity, mean lip:")
    vals = {}
    for lip in (88, -88):
        base = MD.DATA / ("X_%s_lip%d%s" % (xtag, lip, xsuf))
        X = np.load(str(base) + ".npy"); info = json.load(open(str(base) + ".json"))
        Nt, Nth = info["Nt"], info["Nth"]
        for col, p in enumerate(info["pairs"]):
            Xr = X[:, col].reshape(6, Nt, Nth)
            vals.setdefault("".join(p), []).append((Xr[0, :, 0].sum() / np.sqrt(4 * np.pi), Xr[1, :, 0].sum(), np.abs(Xr[0, :, 0]).max()))
    for p, v in vals.items():
        ll = (v[0][0] + v[1][0]) / 2; lm = (v[0][1] + v[1][1]) / 2
        print("   %-5s r h_ll(l=0) -> %.1e   r h_lm(l=1) -> %.1e   (largest l=0 Chebyshev coefficient of h_ll %.1e)" % (p, abs(ll), abs(lm), max(v[0][2], v[1][2])))


if __name__ == "__main__":
    main()
