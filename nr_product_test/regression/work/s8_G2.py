"""Resolve the overtone pairs of the quadratic (6,6) coupling
and the R44 analogue with the pair-resolved (2,2,n)x(3,2,n') product.  Use the Kerr couplings at chi = 0.6864."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403
Q00 = 0.5327970 - 0.0051272j
QP = {(1, 0): 0.5212806 - 0.0029941j, (0, 1): 0.5341153 - 0.0100244j, (1, 1): 0.5456609 - 0.0032451j, (2, 0): 0.4802082 - 0.0209730j, (0, 2): 0.5267188 - 0.0167678j}
QAD, QBC = -0.0976279 - 0.0270099j, -0.0712939 + 0.0518746j
RAB = {(0, 0): -0.0797974 - 0.0034981j, (1, 0): -0.0556538 + 0.0113493j, (0, 1): -0.0954305 + 0.0147196j, (1, 1): -0.0682128 + 0.0254550j}
R02, R12 = 0.2533465 - 0.0163859j, 0.2820381 + 0.0073771j
ang = lambda z: np.degrees(np.angle(z)); T0 = list(range(8, 21, 2))
for name in sys.argv[1:]:
    S = Sim(name); P = Parents(S); U = Pure(S, P, RAB[(0, 0)]); zt = z66_theory(S.chi); e = S.e; A = P.A
    C, _ = lsq(U.c, S.mask(8, 90), [e((4, 4, n)) for n in range(5)])
    Tq = U.a * U.c + sum((QP[k] / Q00 - 1) * A[k[0]] * C[k[1]] * e((2, 2, k[0])) * e((4, 4, k[1])) for k in QP)
    y = S.h(6, 6) - QAD * U.a * U.d - QBC * U.b * U.c
    print(f"== {name} chi_f {S.chi:.4f}: |C44_n| " + ", ".join(f"{abs(x):.3f}" for x in C[:3]) + f";  Z66/theory at t0 = {T0}")
    for lab, tq, qfix in (("G1   (common Q, free)   ", U.a * U.c, None), ("G2-1 (pairs, Q free)   ", Tq, None), ("G0   (common Q = theory)", U.a * U.c, Q00), ("G2-0 (pairs, Q = theory)", Tq, Q00)):
        allv = []; show = ""
        for N6 in (3, 4, 5):
            lin = [e((6, 6, n)) for n in range(N6 + 1)] + [e((7, 6, 0)), S.one]; r = []
            for t0 in T0:
                if qfix is None:
                    c, _ = lsq(y, S.mask(t0), lin + [tq, U.T3]); r.append((c[-1], c[-2]))
                else:
                    c, _ = lsq(y - qfix * tq, S.mask(t0), lin + [U.T3]); r.append((c[-1], qfix))
            allv += [x[0] for x in r]
            if N6 == 4:
                show = " ".join(f"{abs(x[0]/zt):.3f},{ang(x[0]/zt):+5.1f}" for x in r) + ("  Q: " + " ".join(f"{abs(x[1]):.3f}@{ang(x[1]):+.1f}" for x in r[::3]) if qfix is None else "")
        v = np.array(allv) / zt; md = complex(np.median(v.real), np.median(v.imag)); lo, hi = np.percentile(abs(v), [16, 84]); pl, ph = np.percentile(ang(v), [16, 84])
        print(f"   {lab} N6=4: {show}\n      21 fits: median {abs(md):.3f}, {ang(md):+.2f} deg; 68% range {lo:.3f}-{hi:.3f} (half-width {100*(hi-lo)/2:.1f}%), {pl:+.1f}..{ph:+.1f} deg (half-width {(ph-pl)/2:.1f})")
    # R44 analogue
    U0 = Pure(S, P); a = U0.a; b0 = P.B[0] * e((3, 2, 0)); b1 = P.B[1] * e((3, 2, 1)); a1 = A[1] * e((2, 2, 1))
    prod = RAB[(0, 0)] * (a - a1) * b0 + RAB[(1, 0)] * a1 * b0 + RAB[(0, 1)] * (a - a1) * b1 + RAB[(1, 1)] * a1 * b1
    E02 = 2 * A[0] * A[2] * e((2, 2, 0)) * e((2, 2, 2)); E12 = 2 * A[1] * A[2] * e((2, 2, 1)) * e((2, 2, 2))
    T2 = a ** 2 + P.eps01 * P.E01 + P.eps11 * P.E11 + (R02 / (2 * P.R00) - 1) * E02 + (R12 / (2 * P.R00) - 1) * E12
    T44 = list(range(8, 25, 2))
    for N4 in (4, 5):
        lin = [e((4, 4, n)) for n in range(N4 + 1)] + [e((5, 4, 0))]
        for lab, yy in (("unchanged parents, no product", S.h(4, 4)), ("G2-44 pair-resolved theory product", S.h(4, 4) - prod)):
            r = np.array([lsq(yy, S.mask(t0), lin + [T2])[0][-1] / P.R00 for t0 in T44])
            print(f"   h44 N4={N4} {lab}: " + " ".join(f"{abs(x):.3f}" for x in r) + f" | mean {abs(r.mean()):.4f} +- {np.std(abs(r)):.4f}, {ang(r.mean()):+.2f} deg")
