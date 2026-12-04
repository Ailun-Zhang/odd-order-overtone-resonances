"S7b: second-order analogue of estimator G with NO free nonlinear coupling except R44: the product with the (3,2) parent is\nsubtracted with same_sign's coupling R44_(220)(320) (and R44_(221)(320) for the (2,2,1) leg), overtone pairs 01, 11, 02, 12 of the\nmain product from theory, parents purified.  h44 - R_ab [a b]_theory = (4,4,n<=N4) + (5,4,0) + R44 T2,\nT2 = a^2 + eps01 E01 + eps11 E11 + eps02 E02 + eps12 E12.   R44/R44_00 against t0; compare: unchanged; free product column."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403
RAB, RAB1 = -0.0797974 - 0.0034981j, -0.0556538 + 0.0113493j        # (220)(320), (221)(320); factor 2 included
R02, R12 = 0.2533465 - 0.0163857j, 0.2820412 + 0.0073736j
T0 = list(range(4, 29, 2))
for name in sys.argv[1:]:
    S = Sim(name); P = Parents(S); U = Pure(S, P); A = P.A; e = S.e
    eps02 = R02 / (2 * P.R00) - 1; eps12 = R12 / (2 * P.R00) - 1
    E02 = 2 * A[0] * A[2] * e((2, 2, 0)) * e((2, 2, 2)); E12 = 2 * A[1] * A[2] * e((2, 2, 1)) * e((2, 2, 2))
    T2a = U.a ** 2 + P.eps01 * P.E01 + P.eps11 * P.E11; T2b = T2a + eps02 * E02 + eps12 * E12
    b0 = P.B[0] * e((3, 2, 0))
    ab_common = RAB * U.a * P.b                                                  # one coupling for all overtone pairs of a x b
    ab_split = RAB * U.a * b0 + (RAB1 - RAB) * A[1] * e((2, 2, 1)) * b0 + RAB * U.a * P.B[1] * e((3, 2, 1))   # (221)(320) pair from theory
    h44 = S.h(4, 4)
    print(f"== {name} chi_f {S.chi:.4f}: eps02 {eps02.real:+.4f}{eps02.imag:+.4f}i  eps12 {eps12.real:+.4f}{eps12.imag:+.4f}i;  R44/R44_00 (modulus, dphase) at t0 = {T0}")
    for N4 in (4, 5):
        lin = [e((4, 4, n)) for n in range(N4 + 1)] + [e((5, 4, 0))]
        for lab, y, T in (("unchanged (h22^2 only)        ", h44, S.h(2, 2) ** 2), ("free product column           ", None, T2a),
                          ("theory product, common        ", h44 - ab_common, T2a), ("theory product, (221)(320)    ", h44 - ab_split, T2a),
                          ("theory product + 02, 12 pairs ", h44 - ab_split, T2b)):
            if y is None:
                r = [lsq(h44, S.mask(t0), lin + [U.a * P.b, T])[0][-1] / P.R00 for t0 in T0]
            else:
                r = [lsq(y, S.mask(t0), lin + [T])[0][-1] / P.R00 for t0 in T0]
            v = np.array(r[2:11])
            print(f"   N4={N4} {lab}: " + " ".join(f"{abs(x):.3f}" for x in r) + f" | t0 8-24: {abs(v.mean()):.4f} +- {np.std(abs(v)):.4f}, {np.degrees(np.angle(v.mean())):+.2f} deg")
