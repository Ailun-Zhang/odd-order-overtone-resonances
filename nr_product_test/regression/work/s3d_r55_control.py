'S3d: second control, R55 = coefficient of h22 h33 in h55 (odd-m runs), theory = Khera-Ma-Yang fits (accuracy ~1%).\nModels on [t0, 70]: base = (5,5,n<=N5) + (6,5,0) + const + R55 h22 h33;  +x = base + b(t) h33 + h22 exp(-i w430 tau)\n(products with the (3,2,n) and (4,3,0) linear parents, free couplings).  R55/theory at t0 = 4..28.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from reg import *  # noqa: F401,F403
from common import _poly
K = {"pp": ([0.3608, 0.02946, 0.072, -0.8283, 2.78, -4.998, 4.432, -1.568], [-0.1163, 0.09648, 0.1244, -0.7194, 2.51, -4.475, 3.956, -1.391]),
     "pm": ([0.05032, 0.003027, 0.01122, -0.1226, 0.4119, -0.7303, 0.6395, -0.2213], [0.1351, -0.04493, -0.1367, 0.7989, -2.826, 4.871, -4.206, 1.394]),
     "mp": ([0.009195, 0.001647, -0.0009933, 0.005611, -0.02125, 0.04302, -0.04239, 0.01705], [-3.006, -0.1175, -0.05493, 0.1584, -1.219, 2.469, -2.381, 0.8356])}
R = lambda k, chi: _poly(K[k][0], chi) * np.exp(1j * _poly(K[k][1], chi))
T0 = list(range(4, 29, 4))
for name in sys.argv[1:] or ["0006", "0007", "0305"]:
    S = Sim(name); P = Parents(S); rth = R("pp", S.chi) + R("pm", S.chi) - R("mp", S.chi)
    h22, h33, h55 = S.h(2, 2), S.h(3, 3), S.h(5, 5)
    print(f"== {name} chi_f {S.chi:.4f}: R55 theory (KMY) {fmt5(rth)}; R55/theory (modulus, dphase) at t0 = {T0}")
    for N5 in (2, 3):
        for lab, extra in (("base", []), ("+x  ", [P.b * h33, h22 * S.e((4, 3, 0))])):
            r = [lsq(h55, S.mask(t0), [S.e((5, 5, n)) for n in range(N5 + 1)] + [S.e((6, 5, 0)), S.one] + extra + [h22 * h33])[0][-1] / rth for t0 in T0]
            v = np.array(r[2:6])
            print(f"   N5={N5} {lab}: " + " ".join(f"{abs(x):.3f},{np.degrees(np.angle(x)):+5.1f}" for x in r) + f"   | t0 12-24: {abs(v.mean()):.3f} +- {np.std(abs(v)):.3f}")
