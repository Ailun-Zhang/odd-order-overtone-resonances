"chi=0 00c0 end-to-end comparison with helicity (RWZ, Bondi frame), per helicity channel and per lip.\nReads the cached Q of run_channel.py for both mixed beta=-50 lips, solves plain and with kappas=(Omega2,), and compares\nwith helicity chiral_00c0.json (H- strains).  mixed's -88 lip on beta=-50 = helicity 'minus' lip; +88 lip = helicity 'plus'."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import json
from pathlib import Path
import numpy as np
import third_solver as TS
import metric2d as MD

HELICITY_DIR = (_RELEASE_ROOT / 'third_order_schwarzschild/helicity') / "data" / "chiral_00c0.json"
NAMES = ["UUU", "UUB", "UBU", "UBB", "BBU", "BBB"]
MULT = [1, 1, 2, 2, 1, 1]
R29KEY = {"UUU": ("UUU", 1), "UUB": ("UUB", 1), "UBU": ("UB+BU,U", 2), "UBB": ("UB+BU,B", 2), "BBU": ("BBU", 1), "BBB": ("BBB", 1)}


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    nth = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    chi, beta = 0.0, -50.0
    ref = json.load(open(HELICITY_DIR))
    md0 = MD.get_mode(chi, 0)
    W3 = 2 * md0.w - np.conj(md0.w)
    Om2 = md0.w - np.conj(md0.w)
    gr = TS.Grid(chi, beta, N, nth)
    out = {}
    for lip, helicitylip in (("-88", "minus"), ("88", "plus")):
        fn = MD.DATA / ("Q_ch_chi%.4f_n0_b%d_N%d_th%d_n6w_m0_n0_chi0.0000_b-50_N40_10_lip%s_n6_m4_n0_chi0.0000_b-50_N24_10.npz"
                        % (chi, int(beta), N, nth, lip))
        Q = np.load(fn)["Q"]
        for mode, kap in (("plain", ()), ("kappa", (Om2,))):
            H, det = TS.solve(gr, W3, 2, Q, lmax=6, return_details=True, kappas=kap)
            z = sum(MULT[i] * H[i, 2] for i in range(6))
            out[(lip, mode)] = (H[:, 2], z, det['dH_fit'])
            print("lip %s (helicity %s), %s solve:" % (lip, helicitylip, mode))
            for i, nm in enumerate(NAMES):
                key, f = R29KEY[nm]
                rv = complex(*ref[helicitylip][key]["Hm"])
                mine = f * H[i, 2]
                print("   %-4s x%d  same_sign %s  helicity %s  |diff| %.1e  dH_fit %.1e" % (nm, MULT[i], np.round(mine, 9), np.round(rv, 9),
                      abs(mine - rv), MULT[i] * det['dH_fit'][i]))
            rz = complex(*ref[helicitylip]["EEE"]["Hm"])
            print("   EEE      same_sign %s  helicity %s  |diff| %.1e (rel %.1e)" % (np.round(z, 9), np.round(rz, 9), abs(z - rz), abs(z - rz) / abs(rz)))
    for mode_m, mode_p in (("plain", "kappa"), ("kappa", "kappa"), ("plain", "plain")):
        zm = 0.5 * (out[("-88", mode_m)][1] + out[("88", mode_p)][1])
        rz = complex(*ref["mean"]["EEE"]["Hm"])
        print("mean lip (minus %s, plus %s): z = %s   helicity mean %s   |diff| %.1e (rel %.1e)" % (mode_m, mode_p, np.round(zm, 9),
              np.round(rz, 9), abs(zm - rz), abs(zm - rz) / abs(rz)))


if __name__ == "__main__":
    main()
