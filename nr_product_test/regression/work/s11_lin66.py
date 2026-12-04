"""Fit the (6,6) strain with linear (7,6,n<=M6) overtones. Use the measured quadratic couplings at the tabulated spins and the free-Q comparison otherwise."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403
import json
TH = {float(k): v for k, v in json.loads((WORK / "q66_theory.json").read_text(encoding="utf-8")).items() if not k.startswith("_")}
ang = lambda z: np.degrees(np.angle(z))
Q00 = None
USE_ZAAB = True


def theory(chi, tol=2e-3):
    """Theory block for this spin (within tol), or None."""
    c = min(TH, key=lambda x: abs(x - chi))
    return TH[c] if abs(c - chi) <= tol else None


def setup(S):
    """Returns (y, Tq, T3, Q00 or None): data with the other-parent products subtracted, quadratic and cubic templates."""
    P = Parents(S); e = S.e; th = theory(S.chi)
    if th is not None:
        cx = lambda v: complex(*v); q00 = cx(th["Q00"])
        U = Pure(S, P, cx(th["RAB00"])); C, _ = lsq(U.c, S.mask(8, 90), [e((4, 4, n)) for n in range(5)])
        setup.U, setup.P = U, P                             # Parent amplitudes used by the S12 sensitivity tests.
        Tq = U.a * U.c
        for k, v in th.get("pairs", {}).items():
            n, m = (int(x) for x in k.split(","))
            Tq = Tq + (cx(v) / q00 - 1) * P.A[n] * C[m] * e((2, 2, n)) * e((4, 4, m))
        y = S.h(6, 6) - cx(th["QAD"]) * U.a * U.d - cx(th["QBC"]) * U.b * U.c
        if "ZAAB" in th and USE_ZAAB:                       # cubic product (2,2,0)^2 (3,2,0), same_sign
            y = y - cx(th["ZAAB"]) * U.a ** 2 * U.b
        return y, Tq + (RHO33 * S.h(3, 3) ** 2 if S.odd else 0), U.T3, q00
    c = cols66(S, P, 3, "ot3")
    return S.h(6, 6), c[-2], c[-1], None


def run(S, t0s, M6s=(0, 1, 2), verbose=True):
    y, Tq, T3, Q00 = setup(S); th = Q00 is not None; zt = z66_theory(S.chi); e = S.e; out = {}
    for M6 in M6s:
        for qfix in ((None, Q00) if th else (None,)):
            allv = []; row = ""
            for N6 in (3, 4, 5):
                lin = [e((6, 6, n)) for n in range(N6 + 1)] + [e((7, 6, n)) for n in range(M6 + 1)] + [S.one]; r = []
                for t0 in t0s:
                    if qfix is None:
                        c, _ = lsq(y, S.mask(t0), lin + [Tq, T3])
                    else:
                        c, _ = lsq(y - qfix * Tq, S.mask(t0), lin + [T3])
                    r.append(c[-1] / zt)
                allv += r
                if N6 == 4:
                    row = " ".join(f"{abs(x):.3f},{ang(x):+5.1f}" for x in r)
            v = np.array(allv); md = complex(np.median(v.real), np.median(v.imag)); lo, hi = np.percentile(abs(v), [16, 84]); pl, ph = np.percentile(ang(v), [16, 84])
            out[(M6, qfix is not None)] = (md, lo, hi, pl, ph)
            if verbose:
                print(f"   M6={M6} {'Q=theory' if qfix is not None else 'Q free  '}: median {abs(md):.3f}, {ang(md):+.2f}; 68% {lo:.3f}-{hi:.3f} ({100*(hi-lo)/2:.1f}%), {pl:+.1f}..{ph:+.1f} deg ({(ph-pl)/2:.1f}) | N6=4: {row}")
    return out


if __name__ == "__main__":
    name = sys.argv[1]; S = Sim(name)
    w0 = {"0001": 10, "0005": 10, "0006": 10, "0007": 10, "0305": 8, "0002": 10, "0003": 12, "0004": 14}[name]; t0s = list(range(w0 - 2, w0 + 11, 2))
    print(f"== {name} chi_f {S.chi:.4f}: Z66/theory, t0 = {t0s}")
    o = run(S, t0s)
    if len(sys.argv) > 2:
        for i in (0, 1):
            ov = run(Sim(name, variant=i), t0s, verbose=False)
            print(f"   variant {i}: shift of the median: " + "; ".join(f"M6={k[0]} {'Qth' if k[1] else 'Qfree'} {100*abs(ov[k][0]-o[k][0]):.2f}%" for k in o))
