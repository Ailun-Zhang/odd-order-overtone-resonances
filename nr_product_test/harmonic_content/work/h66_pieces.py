'H66 pieces.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path
import numpy as np
WORK = Path(__file__).resolve().parent
W = {}
for r in csv.DictReader(open(WORK / "qnm_harmonic_content.csv")):
    if abs(float(r["chi"]) - 0.692085) < 1e-9:
        W[(int(r["l"]), int(r["m"]), int(r["n"]))] = complex(float(r["Re"]), float(r["Im"]))
z = np.load(_RELEASE_ROOT / "overtone_fits/calibration/work/data/0305_Lev6_R0267_SR_allmodes.npz"); mf = float(z["mf"]); t = z["t"]; tau = t / mf
md = lambda l, m: z["modes"][:, l * (l + 1) + m]
h22, h44, h66, h33 = md(2, 2), md(4, 4), md(6, 6), md(3, 3)
e = lambda w: np.exp(-1j * w * tau); one = np.ones_like(tau, dtype=complex)
Z66 = 0.0334905 - 0.0019453j; R44 = 0.13976 - 0.00281j; rho = (1.65 - 0.241j) / (1.85 - 0.134j)
msk = (t >= 3) & (t <= 70)
lincols = [e(W[(6, 6, n)]) for n in range(4)] + [e(W[(7, 6, 0)]), one]
TQ = h22 * (h44 - R44 * h22 ** 2) + rho * h33 ** 2
X = np.column_stack(lincols + [TQ])[msk]; s = np.linalg.norm(X, axis=0)
c, *_ = np.linalg.lstsq(X / s, (h66 - Z66 * h22 ** 3)[msk], rcond=None); c = c / s
lin = sum(c[i] * lincols[i] for i in range(len(lincols))); quad = c[-1] * TQ; cub = Z66 * h22 ** 3
res = (h66 - lin - quad - cub)[msk]
print(f"fit on [3, 70] M_i: Q = {c[-1]:.4f}; rms residual {np.sqrt(np.mean(abs(res)**2)):.2e}; linear amplitudes (6,6,0..3), (7,6,0), const: " + ", ".join(f"{abs(x):.2e}" for x in c[:-1]))
np.savez_compressed(WORK / "h66_pieces_0305.npz", t=t, tau=tau, h22=h22, h44=h44, h66=h66, lin=lin, quad=quad, cub=cub, mf=mf, Z66=Z66, R44=R44, Q=c[-1])
m = (t >= 3) & (t <= 60); dtau = np.gradient(tau)
nrm = lambda y: np.sqrt(np.sum(abs(y[m]) ** 2 * dtau[m]))
A0 = 1.0255; w0 = W[(2, 2, 0)]
tone = Z66 * A0 ** 3 * np.exp(-3j * w0 * tau)            # modulus only matters: fundamental-only cubic QNM tone referred to the peak
print(f"white-noise norms on [3, 60] M_i: h22 {nrm(h22):.4f}; h66 {nrm(h66):.5f}; linear part {nrm(lin):.5f}; quadratic part {nrm(quad):.5f}; cubic part {nrm(cub):.5f};"
      f" nonlinear part (quad + cub) {nrm(quad + cub):.5f}")
print(f"fundamental-only cubic tone |Z66||A0|^3 exp(-3 gamma0 tau): norm {nrm(tone):.5f}  -> {nrm(tone)/nrm(cub):.2f} times the cubic content actually present ({nrm(tone)/nrm(h66):.2f} times the whole harmonic)")
for x in (3, 5, 8, 12, 20):
    i = np.argmin(abs(t - x))
    print(f"   t = {x:2d}: |tone| = {abs(tone[i]):.2e}, |Z66 h22^3| = {abs(cub[i]):.2e}, |h66| = {abs(h66[i]):.2e}")
