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


def compute(chi, nmax=0, steps=None):
    out = {}
    guesses = {0: 0.37367168441804 - 0.08896231568894j, 1: 0.34671099687916 - 0.27391487529123j}
    for n in range(nmax + 1):
        w = guesses[n]
        grid = np.linspace(0, chi, int(np.ceil(chi / 0.005)) + 1) if chi > 0 else [0.0]   # 0.05 jumped to n=1 at chi=0.95
        for c in grid:
            w, A, ls, b = M.qnm(c, 2, 2, n, -2, w)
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
