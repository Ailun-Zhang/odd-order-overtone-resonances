'T one_overtone.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import importlib.util
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
ONE_OVERTONE_DIR = (_RELEASE_ROOT / 'third_order_schwarzschild/one_overtone') / "work" / "einstein" / "curvature.py"
spec = importlib.util.spec_from_file_location("curvature_one_overtone", ONE_OVERTONE_DIR)
CV = importlib.util.module_from_spec(spec); spec.loader.exec_module(CV)
import third as T3
from common import CHI, parents
from t_radial import jets_to_arrays

ORD = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]
if __name__ == "__main__":
    rp = 1 + np.sqrt(1 - CHI ** 2)
    for chi, r0, th0 in [(CHI, 3.0, 1.0), (CHI, 7.0, 2.3), (CHI, rp * np.exp(1j * np.radians(50) * 0.8) / 0.2, 2.6),
                         (CHI, rp * np.exp(1j * np.radians(88) * 0.8) / 0.2, 0.5), (0.0, 4.0, 0.8)]:
        K, par = parents(chi, r0, th0, N=6, height=False)
        g0 = jets_to_arrays(K.g, 0.0, 0)
        out = []
        for trip in [("U+", "B+", "U-"), ("U+", "B+", "B-"), ("U+", "U-", "B-"), ("B+", "U-", "B-")]:
            f = [par[t] for t in trip]
            met = {(0, 0, 0): g0, (1, 0, 0): jets_to_arrays(*f[0]), (0, 1, 0): jets_to_arrays(*f[1]),
                   (0, 0, 1): jets_to_arrays(*f[2])}
            G = CV.einstein(met, ORD)
            A3 = 6 * T3.values(T3.einstein3(K, *f, n=0))
            A2 = 2 * T3.values(T3.einstein2(K, f[0], f[1], n=0))
            B3, B2 = G[(1, 1, 1)][0], G[(1, 1, 0)][0]
            out.append("%s%s%s: 6G''' %.1e (|.| %.1e) 2G'' %.1e" % (*trip, np.abs(A3 - B3).max() / np.abs(B3).max(),
                                                                   np.abs(B3).max(), np.abs(A2 - B2).max() / np.abs(B2).max()))
        print("chi=%.6f r=%s th=%.2f  " % (chi, np.round(r0, 3), th0) + " | ".join(out), flush=True)
