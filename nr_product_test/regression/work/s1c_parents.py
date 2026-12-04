"S1c: linear QNM content of the harmonics that act as parents: amplitudes referred to t = 0 (peak) of\n  h22: (2,2,n<=N) + (3,2,0)            -> A_n, a32 (the (3,2,0) mode's (2,2) component)\n  h32: (3,2,n<=1) + (2,2,n<=1)         -> B0 = (3,2,0) amplitude in h32, mixing copy of (2,2,0)\n  h44: (4,4,n<=N) + (5,4,0) + R44_th h22^2\n  h54: (5,4,n<=1) + (4,4,n<=1) + R54 h22^2 (free)\nfor several start times; stability shows what is determined.  Usage: python -B s1c_parents.py <sim> [...]"

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from common import *  # noqa: F401,F403

for name in sys.argv[1:]:
    S = Sim(name); t = S.t
    h22, h32, h44, h54 = S.h(2, 2), S.h(3, 2), S.h(4, 4), S.h(5, 4)
    print(f"== {name} chi_f {S.chi:.4f}  (amplitudes referred to t = 0; modulus@phase deg)")
    for N in (1, 2, 3, 5, 7):
        for t0 in (0, 4, 8, 12, 16, 20, 30):
            if (N >= 5 and t0 > 12) or (N <= 2 and t0 < 8) or (N == 3 and (t0 < 4 or t0 > 20)):
                continue
            c, rms = lsq(h22, S.mask(t0, 90), [S.e((2, 2, n)) for n in range(N + 1)] + [S.e((3, 2, 0))])
            print(f"   h22 N={N} t0={t0:2d}: " + " ".join(f"A{n}={abs(c[n]):.3f}@{np.degrees(np.angle(c[n])):+6.1f}" for n in range(min(N + 1, 4))) + f"  a32={abs(c[-1]):.2e}@{np.degrees(np.angle(c[-1])):+6.1f}  rms {rms:.1e}")
    for t0 in (10, 16, 20, 30, 40):
        c, rms = lsq(h32, S.mask(t0, 90), [S.e((3, 2, 0)), S.e((3, 2, 1)), S.e((2, 2, 0)), S.e((2, 2, 1))])
        print(f"   h32 t0={t0:2d}: B0={abs(c[0]):.4f}@{np.degrees(np.angle(c[0])):+6.1f}  B1={abs(c[1]):.3f}@{np.degrees(np.angle(c[1])):+6.1f}  copy(220)={abs(c[2]):.4f}@{np.degrees(np.angle(c[2])):+6.1f}  copy(221)={abs(c[3]):.3f}  rms {rms:.1e}   |h32(t0)| {abs(h32[np.argmin(abs(t-t0))]):.2e}")
    rth = r44_kmy(S.chi)
    for N in (2, 3, 4):
        for t0 in (8, 12, 16, 20, 30):
            c, rms = lsq(h44 - rth * h22 ** 2, S.mask(t0, 90), [S.e((4, 4, n)) for n in range(N + 1)] + [S.e((5, 4, 0))])
            print(f"   h44lin N={N} t0={t0:2d}: " + " ".join(f"C{n}={abs(c[n]):.4f}@{np.degrees(np.angle(c[n])):+6.1f}" for n in range(min(N + 1, 3))) + f"  copy(540)={abs(c[-1]):.2e}@{np.degrees(np.angle(c[-1])):+6.1f}  rms {rms:.1e}")
    for t0 in (10, 16, 20, 30):
        c, rms = lsq(h54, S.mask(t0, 90), [S.e((5, 4, 0)), S.e((5, 4, 1)), S.e((4, 4, 0)), S.e((4, 4, 1)), h22 ** 2])
        print(f"   h54 t0={t0:2d}: D0={abs(c[0]):.2e}@{np.degrees(np.angle(c[0])):+6.1f}  D1={abs(c[1]):.2e}  copy(440)={abs(c[2]):.2e}@{np.degrees(np.angle(c[2])):+6.1f}  R54={abs(c[4]):.4f}@{np.degrees(np.angle(c[4])):+6.1f}  rms {rms:.1e}   |h54(t0)| {abs(h54[np.argmin(abs(t-t0))]):.2e}")
