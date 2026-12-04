"""S2b: sizes of the linear modes that the cubic regression does not model, from the neighbouring harmonics:
(7,6,n) content of h76 and (8,6,0) content of h86 (late-time fits), times the computed spherical-spheroidal mixing into (6,6).
Usage: python -B s2b_linear_content.py <sim> [...]
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from common import *  # noqa: F401,F403
from qnm_leaver import mixing

for name in sys.argv[1:]:
    S = Sim(name); h76, h86, h66 = S.h(7, 6), S.h(8, 6), S.h(6, 6)
    m760 = mixing(7, 6, 0, S.chi, S.W[(7, 6, 0)]); m761 = mixing(7, 6, 1, S.chi, S.W[(7, 6, 1)]); m860 = mixing(8, 6, 0, S.chi, S.W[(8, 6, 0)])
    m660 = mixing(6, 6, 0, S.chi, S.W[(6, 6, 0)])
    print(f"== {name} chi_f {S.chi:.4f}: mixing into spherical (6,6): from (7,6,0) {fmt(m760[6])}, (7,6,1) {fmt(m761[6])}, (8,6,0) {abs(m860[6]):.4f}@{np.degrees(np.angle(m860[6])):+.0f};  (6,6,0) into (7,6): {fmt(m660[7])}, into (8,6): {abs(m660[8]):.4f}")
    for t0 in (20, 30, 40):
        c7, r7 = lsq(h76, S.mask(t0, 90), [S.e((7, 6, 0)), S.e((7, 6, 1)), S.e((6, 6, 0)), S.e((6, 6, 1)), S.one])
        c8, r8 = lsq(h86, S.mask(t0, 90), [S.e((8, 6, 0)), S.e((7, 6, 0)), S.e((6, 6, 0)), S.one])
        print(f"   t0={t0}: h76: (7,6,0) {abs(c7[0]):.2e}@{np.degrees(np.angle(c7[0])):+5.0f}, (7,6,1) {abs(c7[1]):.2e}, copy(660) {abs(c7[2]):.2e}, rms {r7:.1e}  ->  in h66: (7,6,0) {abs(c7[0]*m760[6]):.2e}, (7,6,1) {abs(c7[1]*m761[6]):.2e}"
              f" | h86: (8,6,0) {abs(c8[0]):.2e}, rms {r8:.1e}  ->  in h66: {abs(c8[0]*m860[6]):.2e}")
