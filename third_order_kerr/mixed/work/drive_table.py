"""Drive and scaled drive for the near-degenerate pair:
  Delta(chi) = 2 w220 - conj(w220) - w221 (M = 1),  d = |Delta| / gamma_221,
  DRIVE(chi) = -i Delta Z00c0,  EPSK(chi) = 2 (1 + eps) DRIVE(chi),  eps = sqrt(1 - chi^2).
Z00c0 = full (2,2) coupling (mean lip, KY normalization) from the mixed production files (spin_table.zs); chi = 0 uses the Schwarzschild helicity sum at 1e-9 precision.  QNM frequencies: modes.qnm (Leaver) by spin continuation from chi = 0, cached in data/qnm_220_221.json."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
import sys
import json
import numpy as np
import modes as M
import spin_table as ST

D = ST.D
QFILE = os.path.join(D, "qnm_220_221.json")
GUESS = {0: 0.37367168441804 - 0.08896231568894j, 1: 0.34671099687916 - 0.27391487529123j}
R29_CHI0 = 0.1349724464 + 0.0172575460j
R29_UUU_CHI0 = -0.0045976282 + 0.0046899957j   # UUU contribution to the neutral mean-lip coupling.
# Absolute errors of the spherical (2,2) mixed coupling, including the Schwarzschild helicity result.
ERR = {0.0: 1e-8, 0.3: 3e-4, 0.5: 3e-4, 0.692085: 1e-4}
# rule-A value: chi* non-rule-A part checked against KY Table I to 1.4e-5; 0.3/0.5 against KY markers (8e-5, 1.5e-4)
ERR_RULEA = {0.0: 1e-8, 0.3: 2e-4, 0.5: 2e-4, 0.692085: 3e-5}
R29_RULEA_CHI0 = (0.0141677829 - 0.0050776410j) + (0.0475882746 + 0.0098836095j)   # helicity BBU + UB+BU,U (mean lip)
EXTRA_ERR = os.path.join(D, "z00c0_errors.json")   # later spins: {"0.8": 3e-4, "ruleA_0.8": 2e-4, ...}


def track(n, chi, h0=0.005, hmin=1e-5):
    """Leaver root of overtone n continued in spin with an adaptive step: a step is accepted only if w moves by less than
    a few times the previous move (no branch jump); step 0.005 below 0.9, then <= 0.0005. (0.99 n=1 jumped to n=2 with 0.005.)"""
    if chi == 0:
        return M.qnm(0.0, 2, 2, n, -2, GUESS[n])[0]
    c, w = 0.0, M.qnm(0.0, 2, 2, n, -2, GUESS[n])[0]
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


def qnm_pair(chi):
    cache = json.load(open(QFILE)) if os.path.exists(QFILE) else {}
    key = "%.6f" % chi
    if key not in cache:
        res = {}
        for n in (0, 1):
            res[str(n)] = [z.real for z in [track(n, chi)]] + [track(n, chi).imag]
        cache[key] = res
        json.dump(cache, open(QFILE, "w"), indent=1)
    return complex(*cache[key]["0"]), complex(*cache[key]["1"])


def z00c0(chi):
    if chi == 0.0:
        return R29_CHI0
    r = ST.zs(chi)
    return None if r is None else r[2]["full"]


def err(chi):
    e = dict(ERR)
    if os.path.exists(EXTRA_ERR):
        e.update({float(k): v for k, v in json.load(open(EXTRA_ERR)).items() if not k.startswith("ruleA_")})
    return e.get(round(chi, 6))


def err_ruleA(chi):
    """absolute (complex-distance) uncertainty of the rule-A value; file key "ruleA_<chi>" in z00c0_errors.json"""
    e = dict(ERR_RULEA)
    if os.path.exists(EXTRA_ERR):
        e.update({float(k[6:]): v for k, v in json.load(open(EXTRA_ERR)).items() if k.startswith("ruleA_")})
    return e.get(round(chi, 6))


def c(z, nd=7):
    return "%.*f %s %.*f i" % (nd, z.real, "-" if z.imag < 0 else "+", nd, abs(z.imag))


def main():
    chis = [float(x) for x in sys.argv[1:]] or [0.0, 0.1, 0.3, 0.5, 0.692085, 0.8, 0.9, 0.95]
    for chi in chis:
        Z = z00c0(chi)
        if Z is None:
            continue
        w0, w1 = qnm_pair(chi)
        Dl = 2 * w0 - np.conj(w0) - w1
        d = abs(Dl) / (-w1.imag)
        eps = np.sqrt(1 - chi * chi)
        drive = -1j * Dl * Z
        epsk = 2 * (1 + eps) * drive
        e = err(chi)
        es = "" if e is None else "  (err %.1e)" % (abs(Dl) * e)
        es2 = "" if e is None else "  (err %.1e)" % (2 * (1 + eps) * abs(Dl) * e)
        tag = "%g" % chi
        print("chi = %s: w220 = %s, w221 = %s, eps = %.6f, Z00c0 = %s +- %s" % (tag, c(w0, 8), c(w1, 8), eps, c(Z), "n/a" if e is None else "%.0e" % e))
        print("Delta(%s) = %s, d = %.5f" % (tag, c(Dl, 7), d))
        print("DRIVE(%s) = %s%s" % (tag, c(drive, 7), es))
        print("EPSK(%s) = %s%s" % (tag, c(epsk, 7), es2))
        uuu = R29_UUU_CHI0 if chi == 0.0 else ST.zs(chi)[2]["ch"]["UUU"]
        print("Z00c0(%s) = %s%s   (complex distance)" % (tag, c(Z, 7), "" if e is None else "  (err %.1e)" % e))
        if chi == 0.0:
            ra = R29_CHI0 - R29_RULEA_CHI0
        else:
            r2 = ST.zs(chi)[2]
            ra = r2["full"] - r2["ruleA"]
        ea = err_ruleA(chi)
        print("RULEA(%s) = %s%s   (Z00c0 minus the BBU and UB+BU,U channel groups; KY-comparable)" % (tag, c(ra, 7), "" if ea is None else "  (err %.1e)" % ea))
        print("UUU(%s) = %s   (UUU channel of Z00c0(2,2), same normalization)" % (tag, c(uuu, 7)))


if __name__ == "__main__":
    main()
