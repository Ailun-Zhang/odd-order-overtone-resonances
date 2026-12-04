'populations S4a: informative priors on the n >= 2 overtone amplitudes (h22-only, LISA weighting, as tab:frequency / calibration s4).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from family import ROOT  # noqa: E402
sys.path.insert(0, str((_RELEASE_ROOT / 'overtone_fits/calibration') / "work"))
from common import W, Z_CASES, Whitener, drive_from_z, exp_col, regular_col, nr_cce, eight_tone_amplitudes  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
o = drive_from_z(Z_CASES["ratio"])
K = o["K"]
amps = eight_tone_amplitudes(N=7)
cce, _ = nr_cce()
for det in ("LISA", "O5"):
    wh = Whitener(det, t0=3.0, step=0.05, length=65536)
    rho_unit = np.linalg.norm(wh(cce(wh.t)))
    U = [wh(exp_col(W[n], wh.tau)) for n in range(8)]
    Rc = wh(regular_col(wh.tau))
    print(f"\n[{det}] rho_unit = {rho_unit:.4e}; |K| = {abs(K):.4e}")
    for N in (4, 5, 7):
        X = np.column_stack(U[:N + 1] + [Rc])
        G = (X.conj().T @ X)

        def sigK(rho, eps):
            F = (rho / rho_unit) ** 2 * G
            P = np.zeros(N + 2)
            if eps is not None:
                P[2:N + 1] = 1 / (eps * abs(amps[2:N + 1])) ** 2
            return np.sqrt(np.linalg.inv(F + np.diag(P))[-1, -1].real), F, np.diag(P)

        thr_free = rho_unit * np.sqrt(np.linalg.inv(G)[-1, -1].real) / abs(K)
        X1 = np.column_stack(U[:2] + [Rc])
        thr_n1 = rho_unit * np.sqrt(np.linalg.inv(X1.conj().T @ X1)[-1, -1].real) / abs(K)
        line = f"  N={N}: rho* free {thr_free:8.0f} (two-mode limit {thr_n1:.0f}); with priors eps ="
        for eps in (0.01, 0.03, 0.1, 0.3, 1.0):
            f = lambda r: abs(K) - sigK(r, eps)[0]
            r_star = brentq(f, 1.0, 1e7)
            s, F, P = sigK(r_star, eps)
            Finv = np.linalg.inv(F + P)
            # bias from a prior-mean error delta_n = A_n (unit eps'), per mode, worst phase, combined in quadrature
            b = np.sqrt(sum(abs((Finv @ (P[:, n] * amps[n]))[-1]) ** 2 for n in range(2, N + 1)))
            need = s / b                 # eps' at which bias = sigma_K at threshold
            line += f" {eps:g}: {r_star:7.0f} (prior accuracy needed {need:.3f})"
        print(line)
