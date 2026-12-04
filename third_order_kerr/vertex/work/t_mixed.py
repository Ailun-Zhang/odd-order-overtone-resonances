'T mixed.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import json
import importlib.util
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MIXED_DIR = (_RELEASE_ROOT / 'third_order_kerr/mixed') / "work"
sys.path.insert(0, str(MIXED_DIR))
import jets as J
import kerr_np as KN
import parents as PA
import cubic as CU                                         # mixed
spec = importlib.util.spec_from_file_location("tensor_vertex", HERE / "third.py")
T3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(T3)

CH = [("U+", "U+", "U-"), ("U+", "U+", "B-"), ("U+", "B+", "U-"), ("U+", "B+", "B-"), ("B+", "B+", "U-"), ("B+", "B+", "B-")]
d = json.load(open(HERE.parent / "data" / "parents_chi0692.json"))["0"]
md = PA.Mode(0.692085, complex(*d["w"])); md.cU, md.cB = complex(*d["cU"]), complex(*d["cB"])
rng = np.random.default_rng(7)


def carr(T, n=2):
    I = np.array([i for dd in range(n + 1) for i in range(dd, -1, -1)]); Jj = np.array([dd - i for dd in range(n + 1) for i in range(dd, -1, -1)])
    return np.array([[T[a][b].c[I, Jj] for b in range(4)] for a in range(4)])


RP = 1 + np.sqrt(1 - 0.692085 ** 2)
for r0, th0 in [(3.0, 1.0), (7.0, 2.3), (2.2 * np.exp(1j * np.radians(50)), 1.4), (RP * np.exp(1j * np.radians(88) * 0.8) / 0.2, 0.5), (RP * np.exp(1j * np.radians(50) * 0.8) / 0.2, 2.6), (RP * np.exp(1j * np.radians(88) * 0.95) / 0.05, 1.9)]:
    K = KN.Kerr(0.692085, r0, th0, 6, height=True); Kc = KN.Kerr(0.692085, r0, th0, 6, conj=True, height=True)
    par = PA.four(md, K, Kc)
    F = {k: CU.F(K, *v) for k, v in par.items()}
    out = []
    for ch in CH:
        A = carr(CU.einstein3(K, *[F[t] for t in ch]))
        B = carr(T3.einstein3(K, *[par[t] for t in ch], n=2))
        sc = max(np.abs(A).max(), np.abs(B).max())
        out.append("%s%s%s %.1e" % (*ch, np.abs(A - B).max() / sc if sc > 1e-15 else np.abs(A - B).max()))
    # non-vacuum second argument (a random field standing in for h~ with the pair's mode numbers)
    c = (rng.standard_normal((7, 7)) + 1j * rng.standard_normal((7, 7))) * 0.1
    hn = [[J.Jet(c * (1 + a + b), 6) for b in range(4)] for a in range(4)]
    hn = [[hn[min(a, b)][max(a, b)] for b in range(4)] for a in range(4)]
    W2, m2 = par["U+"][1] + par["U-"][1], 0
    A = carr(CU.einstein2(K, F["B+"], CU.F(K, hn, W2, m2), vac=(True, False)))
    B = carr(T3.einstein2(K, par["B+"], (hn, W2, m2), n=2))
    out.append("G''[B+,nonvac] %.1e" % (np.abs(A - B).max() / np.abs(B).max()))
    print("r=%s th=%.2f: " % (np.round(r0, 3), th0) + "  ".join(out), flush=True)
