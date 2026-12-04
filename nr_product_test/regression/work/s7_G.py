"""Compare a free quadratic coefficient with its Kerr value in the h66 regression.
  G1: h66 - Qad a d - Qbc b c [- Zaab a^2 b] = linear (6,6,n<=N6) + (7,6,0) + const + Q a c + Z66 T3      (Q free)
  G0: the same with Q fixed to theory.
Parents purified with the computed mixing; c = h44 - R44_00 (a^2 + overtone pairs) - R44ab a b - (5,4,n) copies.
Prints Z66/theory against t0 for N6 = 3, 4, 5, the fitted Q of G1, the spread over the 21 fits (t0 = w0-2..w0+10), and the
same with the couplings switched off (to see what the theory terms do)."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403

name = sys.argv[1]
cx = lambda s: None if s.lower() == "none" else complex(s.replace("i", "j"))
Qth, Qad, Qbc, R44ab = (cx(x) for x in sys.argv[2:6]); Zaab = cx(sys.argv[6]) if len(sys.argv) > 6 else None
S = Sim(name); P = Parents(S); zt = z66_theory(S.chi)
w0 = {"0001": 10, "0005": 10, "0006": 10, "0007": 10, "0305": 8, "0002": 10, "0003": 12, "0004": 14}[name]
T0 = list(range(w0 - 2, w0 + 11, 2)); ang = lambda z: np.degrees(np.angle(z))
print(f"== {name} chi_f {S.chi:.4f}: theory couplings Q {Qth}, Q_ad {Qad}, Q_bc {Qbc}, R44_ab {R44ab}, Z_aab {Zaab};  parents B0 {fmt(P.B[0])} D0 {abs(P.D[0]):.2e}@{ang(P.D[0]):+.0f}")
# second-order check of the conventions: measured coefficient of the product column in h44 against theory
U = Pure(S, P, R44ab)
if R44ab is not None:
    v = []
    for t0 in (8, 12, 16, 20):
        lin = [S.e((4, 4, n)) for n in range(6)] + [S.e((5, 4, 0))]
        c, _ = lsq(S.h(4, 4), S.mask(t0), lin + [U.a * U.b, U.a ** 2 + P.eps01 * P.E01 + P.eps11 * P.E11]); v.append(c[-2])
    print("   h44: fitted coefficient of a(t) b(t) (purified parents), t0 = 8, 12, 16, 20: " + "  ".join(fmt(x) for x in v) + f"   theory R44_ab {fmt(R44ab)}")


def scan(label, U, qad, qbc, q, zaab):
    allv = []
    for N6 in (3, 4, 5):
        r = [fitG(S, U, t0, N6, qad, qbc, Q=q, Zaab=zaab) for t0 in T0]; allv += [x[0] for x in r]
        print(f"   {label} N6={N6}: " + " ".join(f"{abs(x[0]/zt):.3f},{ang(x[0]/zt):+5.1f}" for x in r) + ("   Q: " + " ".join(fmt(x[1]) for x in r[::2]) if q is None else ""))
    v = np.array(allv) / zt; md = complex(np.median(v.real), np.median(v.imag)); lo, hi = np.percentile(abs(v), [16, 84]); pl, ph = np.percentile(ang(v), [16, 84])
    print(f"   {label}: median {abs(md):.3f}, {ang(md):+.2f} deg; 68% range {lo:.3f}-{hi:.3f} (half-width {100*(hi-lo)/2:.1f}%), {pl:+.1f}..{ph:+.1f} deg (half-width {(ph-pl)/2:.1f})")


print(f"   Z66/theory (modulus, dphase) at t0 = {T0}")
U0 = Pure(S, P, None)
scan("no theory terms (purified parents)  ", U0, 0, 0, None, None)
scan("G1 (Q free)                         ", U, Qad or 0, Qbc or 0, None, None)
if Qth is not None:
    scan("G0 (Q fixed)                        ", U, Qad or 0, Qbc or 0, Qth, None)
if Zaab is not None:
    scan("G1 + Z_aab                          ", U, Qad or 0, Qbc or 0, None, Zaab)
    if Qth is not None:
        scan("G0 + Z_aab                          ", U, Qad or 0, Qbc or 0, Qth, Zaab)
