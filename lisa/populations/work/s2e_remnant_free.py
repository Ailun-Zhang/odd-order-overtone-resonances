'populations S2e: drive threshold in the exact two-polarization (angular) analysis with the remnant mass and spin free.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
RESP_ARG = sys.argv[1] if len(sys.argv) > 1 else "lisa"
NSKY = int(sys.argv[2]) if len(sys.argv) > 2 else 16
sys.argv = ["s2c", "1e6", "1", "ky", "3:5:4", "70", RESP_ARG]
import numpy as np  # noqa: E402
import s2c_lisa_inclination as S  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
ACQUISITION_DIR = (_RELEASE_ROOT / 'nr_product_test/acquisition') / "data" / "physics_qnm_derivatives_0305.csv"
DW22 = [complex(float(r["domega_dchi_re"]), float(r["domega_dchi_im"])) for r in csv.DictReader(open(ACQUISITION_DIR))]
aux = list(csv.DictReader(open(S.WK / "qnm_aux.csv", encoding="utf-8")))
DW32 = dict((int(r["n"]), complex(float(r["dw_h_dchi_re"]), float(r["dw_h_dchi_im"]))) for r in aux if int(r["ell"]) == 3)
N, N32, T0 = 5, 4, 3.0
g = S.Grid(T0)
tau = g.tau
tones = []                                    # (c22 series, c32 series, omega, domega/dchi)
for n in range(N + 1):
    u = S.exp_col(S.W[n], tau)
    tones.append((u, S.P22[n] * u, S.W[n], DW22[n]))
for k in range(N32):
    w = S.exp_col(S.M32[k], tau)
    tones.append((S.P32[k] * w, w, S.M32[k], DW32[k]))
one = np.ones_like(tau, dtype=complex)
base = [S.column_ffts(g, a, b) for a, b, _, _ in tones] + [S.column_ffts(g, one, 0 * one), S.column_ffts(g, 0 * one, one)]
drive = S.column_ffts(g, *S.joint_col(S.CH["00c0"], tau))
data = S.column_ffts(g, S.H22(g.t + S.shift), S.H32(g.t + S.shift))
Kp = S.transport(S.CH["00c0"], T0)
rng = np.random.default_rng(99)
sky = [(np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi)) for _ in range(NSKY)]
print(f"response {RESP_ARG}, t0={T0}, N={N}, n32={N32}, {NSKY} sky draws; ratio rho*(free M,chi)/rho*(fixed)")
for inc in (60.0, 70.0, 80.0):
    Y = S.ylm(np.radians(inc))
    ratios, fixed = [], []
    for s in sky:
        R = g.response(s)
        cols = []
        for cf in base:
            cols += S.real_cols(g, R, cf, Y)
        cols += S.real_cols(g, R, drive, Y)
        X = np.column_stack(cols)
        y = S.detector_vec(g, R, *S.hpx(data, Y, 1.0))
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        amps = [complex(beta[2 * i], beta[2 * i + 1]) for i in range(len(tones))]
        dM22 = sum(a * 1j * om * tau * c22 for a, (c22, c32, om, dw) in zip(amps, tones))
        dM32 = sum(a * 1j * om * tau * c32 for a, (c22, c32, om, dw) in zip(amps, tones))
        dX22 = sum(a * (-1j) * dw * tau * c22 for a, (c22, c32, om, dw) in zip(amps, tones))
        dX32 = sum(a * (-1j) * dw * tau * c32 for a, (c22, c32, om, dw) in zip(amps, tones))
        dM = S.detector_vec(g, R, *S.hpx(S.column_ffts(g, dM22, dM32), Y, 1.0))
        dX = S.detector_vec(g, R, *S.hpx(S.column_ffts(g, dX22, dX32), Y, 1.0))
        pv = np.array([Kp.real, Kp.imag]) / abs(Kp)
        out = []
        for XX in (X, np.column_stack([X, dM, dX])):
            F = XX.T @ XX
            cov = np.linalg.inv(F)
            iK = len(base) * 2
            ck = cov[iK:iK + 2, iK:iK + 2]
            out.append(np.sqrt(pv @ ck @ pv) / abs(Kp))
        rho = np.linalg.norm(S.detector_vec(g, R, *S.hpx(data, Y, 1.0)))
        fixed.append(rho * out[0])
        ratios.append(out[1] / out[0])
    print(f"  iota {inc:.0f}: rho*(fixed) median {np.median(fixed):.0f} [window t0=3 norm]; free/fixed median "
          f"{np.median(ratios):.2f} (16-84%: {np.percentile(ratios, 16):.2f}-{np.percentile(ratios, 84):.2f})")
