'S6b abs snr.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["POPULATIONS_FBAND"] = "2e-5,1.0"
sys.argv = ["s2c", "1e6", "1", "ky", "3:5:4", "70", "lisa"]
import numpy as np  # noqa: E402
import s2c_lisa_inclination as S  # noqa: E402
import lisa_response as lr  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
MSUN_M = 1476.625
GPC_M = 3.0857e25
rng = np.random.default_rng(1234)
sky = [(np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi)) for _ in range(48)]
rows = []
masses = np.logspace(4, 9, 21)
for M in masses:
    S.MASS = float(M)
    g = S.Grid(3.0)
    if len(g.f) < 10:
        continue
    dts = (S.STEP / S.MF) * M * S.M_SUN_S
    amp = M * MSUN_M / GPC_M
    data = S.column_ffts(g, S.H22(g.t + S.shift), S.H32(g.t + S.shift))
    resp = [g.response(s) for s in sky]
    Y0 = S.ylm(0.0)
    rho_ours = np.sqrt(np.mean([np.linalg.norm(S.detector_vec(g, R, *S.hpx(data, Y0, 1.0))) ** 2 for R in resp])) * dts * amp
    ts = 20.0 + (np.arange(int(120 / S.STEP)) * S.STEP - 60.0)
    taus = (ts - 20.0) / S.MF
    s22 = 0.864 * 0.25 * np.exp(-1j * S.W[0].real * taus) * np.exp(S.W[0].imag * np.abs(taus))
    F1 = np.conj(np.fft.fft(np.conj(s22), S.LENGTH))
    F2 = np.conj(np.fft.fft(np.conj(S.P22[0] * s22), S.LENGTH))
    fh = dict(p22=F1[g.ip], m22=F1[g.im], p32=F2[g.ip], m32=F2[g.im])
    rho_B = np.sqrt(np.mean([np.linalg.norm(S.detector_vec(g, R, *S.hpx(fh, Y0, 1.0))) ** 2 for R in resp])) / np.sqrt(2) * dts * amp
    rows.append(dict(Mz=M, rho_ours_1Gpc=rho_ours, rho_B_eta025_1Gpc=rho_B, c=rho_ours / rho_B))
    print(f" M_z = {M:9.3e}: rho_ours(1 Gpc) = {rho_ours:10.4g}, rho_Bhagwat(eta=0.25, 1 Gpc) = {rho_B:10.4g}, c = {rho_ours/rho_B:.3f}")
out = Path(__file__).resolve().parents[1] / "data" / "s6b_abs_snr.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
# check: equal-mass 1e6 Msun total at D_L = 2 Gpc (z ~ 0.36 for Planck-like cosmology), M_f ~ 0.952e6 source
z_chk = 0.364
Mz = 0.952e6 * (1 + z_chk)
lm, lr_ = np.log10([r["Mz"] for r in rows]), np.log10([r["rho_B_eta025_1Gpc"] for r in rows])
rB = 10 ** np.interp(np.log10(Mz), lm, lr_) / 2.0
print(f"\ncheck vs Bhagwat+22 (equal mass, 1e6 Msun total, 2 Gpc; M_f,z = {Mz:.3e}): rho_Bhagwat-convention = {rB:.0f} (paper: ~2000)")
