"""Near-horizon fill study on the M3 pure-gauge sources (production-like: ORG parent x Hertz reconstruction + G''),
dense auxiliary grid.  Table of (ufill, ufit_hi, nfit) vs the exact reduced psi4 of L_xi x; checks that the default
fill and its dH_fit error bar are reliable.  Usage: python -B t_m3w.py chi beta N nth exch"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import os
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import third_solver as TS
import t_m3 as T3M
from mode_data import get_mode


def main():
    chi, beta, N, nth, exch = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    workers = int(os.environ.get("CUBIC_WORKERS", "3"))
    st = T3M.setup(chi, exch)
    name, n = st["spec"]
    md = get_mode(chi, n)
    wx = md.w if name in ("U+", "B+") else md.wm
    mx = 2 if name in ("U+", "B+") else -2
    W3, m3 = wx + st["W2"], mx + st["m2"]
    gr = TS.Grid(chi, beta, N, nth)
    data = os.path.join(os.path.dirname(__file__), "..", "data")
    res = {}
    for case in ("q0", "q-1"):
        fn = os.path.join(data, "Q_m3w_%s_%s_chi%.4f_b%d_N%d_th%d.npz" % (case, exch, chi, int(beta), N, nth))
        if os.path.exists(fn):
            Q = np.load(fn)["Q"]
        else:
            jobs = [(chi, r0, t0, case, exch) for r0 in gr.radii() for t0 in gr.th]
            with ProcessPoolExecutor(workers) as ex:
                vals = list(ex.map(T3M.Q_point, jobs, chunksize=2))
            Q = np.array(vals).reshape(len(gr.radii()), len(gr.th))
            np.savez(fn, Q=Q)
        Hex, raw = T3M.exact_H(chi, beta, case, exch, W3, m3)
        res[case] = (Q, Hex)
        print("case %s exact H22 %s H32 %s" % (case, np.round(Hex[2], 10), np.round(Hex[3], 10)), flush=True)
    scale = abs(res["q0"][1][2])
    print("errors |H22 - exact| / |H22(q0)| for q0 and q-1; columns: fill -> err_q0 err_q-1 dH_fit(q0) dH_fit(q-1)")
    fills = [(uf, uh, nf) for uf in (0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20) for uh in (0.4, 0.5, 0.6) for nf in (9, 11, 13)]
    fills += [(uf, uh, nf, uw) for uf in (0.06, 0.08, 0.10) for uh in (0.5, 0.6) for nf in (11, 13) for uw in (0.08, 0.12)]
    for fl in fills:
            if True:
                out = []
                for case in ("q0", "q-1"):
                    Q, Hex = res[case]
                    H, det = TS.solve(gr, W3, m3, Q, lmax=6, return_details=True, fill=fl)
                    out.append((abs(H[2] - Hex[2]) / scale, det['dH_fit'][0] / scale))
                print("  fill %s: %.1e %.1e   dH_fit %.1e %.1e" % (str(fl), out[0][0], out[1][0], out[0][1], out[1][1]), flush=True)


if __name__ == "__main__":
    main()
