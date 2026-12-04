"""Magnitudes of G'''[x1,x2,x3] for the six ordered helicity channels (values and jets to order 2), compared with
the size of the individual cubic products; also G''[x,y] for the pairs and the tetrad structure of the parents."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
import kerr_np as KN
import third as T3
from common import CHI, parents, coeff_array

CH = [("U+", "U+", "U-"), ("U+", "U+", "B-"), ("U+", "B+", "U-"), ("U+", "B+", "B-"), ("B+", "B+", "U-"), ("B+", "B+", "B-")]
if __name__ == "__main__":
    for chi, r0, th0 in [(CHI, 3.0, 1.0), (CHI, 7.0, 2.3), (CHI, 2.2 * np.exp(1j * np.radians(50)), 1.4), (0.0, 4.0, 0.8)]:
        K, par = parents(chi, r0, th0, N=6, height=True)
        l, n, m, mb = [np.array([x.val for x in v]) for v in (K.l_u, K.n_u, K.m_u, K.mb_u)]
        line = []
        for t in ("U+", "B+", "U-", "B-"):
            hv = KN.vals(par[t][0])
            comp = {"ll": l @ hv @ l, "lm": l @ hv @ m, "lmb": l @ hv @ mb, "mmb": m @ hv @ mb, "ln": l @ hv @ n,
                    "nm": n @ hv @ m, "nmb": n @ hv @ mb, "mm": m @ hv @ m, "mbmb": mb @ hv @ mb, "nn": n @ hv @ n}
            big = max(abs(v) for v in comp.values())
            line.append("%s{%s}" % (t, ",".join(k for k, v in comp.items() if abs(v) > 1e-10 * big)))
        print("chi=%.6f r=%s th=%.2f nonzero Kinnersley components (upper-tetrad contractions): %s"
              % (chi, np.round(r0, 3), th0, " ".join(line)))
        sizes = {t: np.abs(coeff_array(par[t][0], 2)).max() for t in par}
        for ch in CH:
            G = coeff_array(T3.einstein3(K, *[par[t] for t in ch], n=2), 2)
            prod = sizes[ch[0]] * sizes[ch[1]] * sizes[ch[2]]
            print("   G'''[%s,%s,%s]: max|coeff to order 2| = %.3e   (|x1||x2||x3| = %.3e)" % (*ch, np.abs(G).max(), prod))
        for p, q in [("U+", "U-"), ("B+", "B-"), ("U+", "B-"), ("B+", "U-"), ("U+", "U+"), ("U+", "B+"), ("B+", "B+")]:
            G = coeff_array(T3.einstein2(K, par[p], par[q], n=2), 2)
            print("   G''[%s,%s]: max|coeff| = %.3e   (|x||y| = %.3e)" % (p, q, np.abs(G).max(), sizes[p] * sizes[q]))
