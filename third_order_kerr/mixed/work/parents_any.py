'Parents (2,2,n) at any spin: QNM by spin continuation from chi=0, ORG normalization (t_chi0.normalize: unit spherical\n(2,2) strain for U+ in H- and B+ in H+), cached to data/parents_chi%.4f.json (same keys as scoping parents_chi0692.json).'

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
import parents as PA
import metric2d as MD
from normalize_org import normalize


def track(n, chi, guess, h0=0.005, hmin=1e-5):
    """Leaver root of overtone n continued in spin with an adaptive step: a step is accepted only if w moves by less than
    a few times the previous move (no branch jump); step 0.005 below 0.9, then <= 0.0005.  Fixed steps jumped to the
    next overtone (0.05 at 0.95 for n=0; 0.005 at 0.99 for n=1 and at 0.995 for n=0)."""
    if chi == 0:
        return M.qnm(0.0, 2, 2, n, -2, guess)[0]
    c, w = 0.0, M.qnm(0.0, 2, 2, n, -2, guess)[0]
    dprev = None
    while c < chi - 1e-15:
        h = min(h0 if c < 0.9 else 0.0005, chi - c)
        while True:
            w1 = M.qnm(c + h, 2, 2, n, -2, w)[0]
            d = abs(w1 - w) / h
            if dprev is None or d < 3 * dprev + 0.5 or h < hmin:
                break
            h /= 2
        c, w, dprev = c + h, w1, d
    return w


def compute(chi, nmax=0, steps=None):
    out = {}
    guesses = {0: 0.37367168441804 - 0.08896231568894j, 1: 0.34671099687916 - 0.27391487529123j}
    for n in range(nmax + 1):
        w = track(n, chi, guesses[n])
        w, A, ls, b = M.qnm(chi, 2, 2, n, -2, w)
        md = PA.Mode(chi, w)
        K4, K4p = normalize(md, chi)
        out[str(n)] = dict(w=[w.real, w.imag], A_m2=[complex(A).real, complex(A).imag], cU=[md.cU.real, md.cU.imag],
                           cB=[md.cB.real, md.cB.imag], K4=[K4.real, K4.imag])
    return out


if __name__ == "__main__":
    chi = float(sys.argv[1]); nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    out = compute(chi, nmax)
    fn = MD.DATA / ("parents_chi%.4f.json" % chi)
    json.dump(out, open(fn, "w"), indent=1)
    for n, d in out.items():
        print("chi=%g n=%s w=%s cU=%s cB=%s" % (chi, n, complex(*d["w"]), complex(*d["cU"]), complex(*d["cB"])))
