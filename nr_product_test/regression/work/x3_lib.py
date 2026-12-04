"""X3 library: register extrapolated-strain files as simulations, second-order control and L66-0 on any registered data set."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

from s11_lin66 import *  # noqa: F401,F403
import common
XD = WORK / "xdata"


def reg_sim(tag, label, primary, variants=(), w0=10):
    common.SIMS[tag] = (label, str(XD / primary), [str(XD / v) for v in variants], (w0, w0 + 6))
    return tag


def r44_ctrl(S, t0s=range(12, 25, 2)):
    """Second-order control: (4,4,n<=5) + (5,4,n<=2) + R44 T2 after subtracting same_sign's (2,2)x(3,2) product (common coupling)."""
    P = Parents(S); th = theory(S.chi); U = Pure(S, P); e = S.e
    y = S.h(4, 4) - (complex(*th["RAB00"]) * U.a * P.b if th is not None else 0)
    T2 = U.a ** 2 + P.eps01 * P.E01 + P.eps11 * P.E11
    lin = [e((4, 4, n)) for n in range(6)] + [e((5, 4, n)) for n in range(3)]
    r = np.array([lsq(y, S.mask(t0), lin + [T2])[0][-1] / P.R00 for t0 in t0s])
    return r.mean(), float(np.std(abs(r)))


def z66_l660(S, w0):
    t0s = list(range(w0 - 2, w0 + 11, 2)); o = run(S, t0s, M6s=(1, 2), verbose=False)
    return o[(1, True)], o[(2, True)][0]


def line(tag, w0, variants=True):
    S = Sim(tag); r, sc = r44_ctrl(S); (md, lo, hi, pl, ph), m2 = z66_l660(S, w0)
    s = f"{tag:16s} chi {S.chi:.4f}: R44/R00 {abs(r):.4f} +- {sc:.4f}, {ang(r):+.2f} deg | Z66/th {abs(md):.3f}, {ang(md):+.2f}; 68% {lo:.3f}-{hi:.3f} ({100*(hi-lo)/2:.1f}%), {pl:+.1f}..{ph:+.1f} ({(ph-pl)/2:.1f} deg); M6=2: {abs(m2):.3f}"
    if variants:
        for i in range(len(common.SIMS[tag][2])):
            V = Sim(tag, variant=i); (mv, *_), _ = z66_l660(V, w0); s += f"; var{i}: {abs(mv):.3f},{ang(mv):+.1f}"
    return s, md
