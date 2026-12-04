"""Spherical (L,0) strain of the neutral (m=0) second-order field at null infinity, per pair and lip, from the weyl1d
psi4 amplitudes f1 (all spheroidal l <= lmax): H_L = sum_l f1_l b_L^(l) / (4 W^2), s=-2, m=0, c = chi W.  Mean of lips.
Usage: python -B strain20.py chi w1dtag"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import numpy as np
import modes as M
import metric2d as MD

PAIRS = ["B+U-", "U+B-", "U+U-", "B+B-"]


def main():
    chi, tag = float(sys.argv[1]), sys.argv[2]
    d = np.load(MD.DATA / ("w1d_%s.npz" % tag), allow_pickle=True)
    W = complex(d["W"]); lmax = int(d["lmax"])
    sph = {l: M.spheroidal(-2, l, 0, chi * W) for l in range(2, lmax + 1)}
    H = {}
    for ip, p in enumerate(PAIRS):
        for lip in (88, -88):
            HL = {}
            for l in range(2, lmax + 1):
                A, ls, b = sph[l]
                f1 = complex(d["f1_%d_%d_%d" % (ip, lip, l)])
                for L, bL in zip(ls, b):
                    HL[int(L)] = HL.get(int(L), 0) + f1 * bL / (4 * W * W)
            H[(p, lip)] = HL
    for L in (2, 3, 4):
        mean = {p: (H[(p, 88)].get(L, 0) + H[(p, -88)].get(L, 0)) / 2 for p in PAIRS}
        full = sum(mean.values())
        print("chi=%g (%d,0) strain per 2|A0|^2, mean lip:  full (4 pairs) %.9f%+.9fi  (|Im/Re| %.1e)" % (chi, L, full.real, full.imag, abs(full.imag / full.real)))
        for p in PAIRS:
            z = mean[p]
            print("     %-5s %.9f%+.9fi   arg %.2f deg" % (p, z.real, z.imag, np.degrees(np.angle(z)) if abs(z) > 0 else 0))
        sp = mean["U+B-"]
        print("     mode self-pair alone (U+B-): Im/Re = %.4f ; mode+mirror self-pairs: Im = %.1e" % (sp.imag / sp.real, abs((mean["U+B-"] + mean["B+U-"]).imag)))


if __name__ == "__main__":
    main()
