'Timing per node (one core, OPENBLAS_NUM_THREADS=1): third.py vs mixed cubic.py, K.N = 6, chi = 0.692085.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys, time, json, importlib.util
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MIXED_DIR = (_RELEASE_ROOT / 'third_order_kerr/mixed') / "work"
sys.path.insert(0, str(MIXED_DIR))
import kerr_np as KN, parents as PA, cubic as CU
spec = importlib.util.spec_from_file_location("tensor_vertex", HERE / "third.py")
T3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(T3)
d = json.load(open(HERE.parent / "data" / "parents_chi0692.json"))["0"]
md = PA.Mode(0.692085, complex(*d["w"])); md.cU, md.cB = complex(*d["cU"]), complex(*d["cB"])
K = KN.Kerr(0.692085, 3.3, 1.1, 6, height=True); Kc = KN.Kerr(0.692085, 3.3, 1.1, 6, conj=True, height=True)
t0 = time.time(); par = PA.four(md, K, Kc); tp = time.time() - t0
x = [par["U+"], par["B+"], par["U-"]]
def tm(f, k=5):
    t0 = time.time()
    for _ in range(k):
        f()
    return (time.time() - t0) / k * 1e3
print("parents (PA.four, 4 fields): %.0f ms" % (tp * 1e3))
for n in (4, 2, 0):
    print("third.einstein3 n=%d: %.1f ms" % (n, tm(lambda: T3.einstein3(K, *x, n=n))))
print("third.einstein2 n=2: %.1f ms" % tm(lambda: T3.einstein2(K, x[0], x[2], n=2)))
print("third.channel_source n=2 (h~ = parents as stand-ins): %.1f ms" % tm(lambda: T3.channel_source(K, *x, x[0][0], x[1][0], x[2][0], n=2)))
F = [CU.F(K, *f) for f in x]
print("mixed cubic.F setup (3 fields): %.0f ms" % tm(lambda: [CU.F(K, *f) for f in x], 2))
print("mixed cubic.einstein3 (fields prebuilt): %.0f ms" % tm(lambda: CU.einstein3(K, *F), 2))
