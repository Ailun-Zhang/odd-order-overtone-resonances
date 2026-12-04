'Print every calibration observable for a given coupling z of I0^2 conj(I0) at chi* = 0.692085 (KY normalization).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from common import (W, A0, BD, Z_CASES, ROOT, Whitener, drive_from_z, exp_col, regular_col, nr_cce,
                    eight_tone_amplitudes)

WORK = Path(__file__).resolve().parent
arg = sys.argv[1] if len(sys.argv) > 1 else "ratio"
if arg in Z_CASES:
    z = Z_CASES[arg]
elif arg == "tabulated":
    from couplings.kerr_couplings import coupling
    z = coupling("z", 0.692085).value

else:
    z = complex(*map(float, arg.split(",")))

zr = Z_CASES["ratio"]
o = drive_from_z(z)
f = abs(zr) / abs(z)                      # threshold factor relative to the ratio case
print(f"z = {z.real:.6f}{z.imag:+.6f}i  |z| = {abs(z):.5f}  arg = {np.degrees(np.angle(z)):.2f} deg;"
      f"  |z|/|z_KY| = {abs(z)/abs(Z_CASES['KY']):.4f}, /|z_ratio| = {abs(z)/abs(zr):.4f}, /|z_fixed| = "
      f"{abs(z)/abs(Z_CASES['fixed']):.4f}")
print(f"K(+3M_i) = {o['K'].real:.8f}{o['K'].imag:+.8f}i  |K| = {abs(o['K']):.4e};  C/B = {o['CB']:.5f}"
      f"  |C/B| = {abs(o['CB']):.4f}")
print(f"iK/B_d = {o['shift'].real:.8f}{o['shift'].imag:+.8f}i -> {100*o['dfreq']:.3f}% in frequency,"
      f" {100*o['dgamma']:.3f}% in damping rate")

thr = np.loadtxt(WORK / "s1_thresholds_ratio.txt")
dets = ["white", "O5", "ET-D", "CE", "LISA"]
print("\nFree-omega_221 1-sigma rho_RD (tab:frequency; 221 only / 220+221 / 220-224), fixed remnant:")
for d, row in zip(dets, thr):
    print(f"  {d:6s} " + "  ".join(f"{v*f:9.0f}" for v in row))

# remnant mass and spin free (LISA), regular-basis K fit, along the predicted K direction
wh = Whitener("LISA", t0=3.0, step=0.05, length=65536)
tau = wh.tau
cce, _ = nr_cce()
rho_unit = np.linalg.norm(wh(cce(wh.t)))
amps8 = eight_tone_amplitudes()
DWDCHI = np.array([0.43393254163517875 + 0.03636494995102273j, 0.463758523350562 + 0.11562451031239998j,
                   0.5109485400242587 + 0.2112087940448803j, 0.5498402699226395 + 0.3259617393399392j,
                   0.5503053060890951 + 0.4825597057158578j])
U = {n: wh(exp_col(W[n], tau)) for n in range(5)}
Rc = wh(regular_col(tau))
kv = np.array([o["K"].real, o["K"].imag]) / abs(o["K"])
print("\nLISA regular-basis K fit, rho_RD for |K|/sigma = 1 (fixed remnant / remnant mass and spin free):")
for N, amps in [(1, np.array([A0, BD])), (4, amps8[:5])]:
    cols = []
    for n in range(N + 1):
        cols += [U[n], 1j * U[n]]
    cols += [Rc, 1j * Rc]
    Jfix = np.column_stack(cols)
    dlnM = sum(amps[n] * wh(1j * W[n] * tau * exp_col(W[n], tau)) for n in range(N + 1))
    dchi = sum(amps[n] * wh(-1j * tau * DWDCHI[n] * exp_col(W[n], tau)) for n in range(N + 1))
    out = []
    for J in (Jfix, np.column_stack(cols + [dlnM, dchi])):
        cov = np.linalg.inv((J.conj().T @ J).real)
        k = 2 * (N + 1)
        s_al = np.sqrt(kv @ cov[k:k + 2, k:k + 2] @ kv) * rho_unit
        out.append(s_al / abs(o["K"]))
    print(f"  N={N}: {out[0]:9.0f} / {out[1]:9.0f}")

# untracked NR content vs the drive (noiseless CCE fits, LISA weighting; s3b table for z_ratio)
s3b = np.loadtxt(WORK / "s3b_direct_nr_LISA.txt")
print("\nNoiseless SXS:BBH:0305 fits (LISA): |shift from untracked content| / |drive shift| (linear, at Kerr):")
for t0, N in [(3, 1), (3, 3), (3, 4), (4, 4), (6, 1), (6, 3), (10, 2)]:
    r = s3b[(s3b[:, 0] == t0) & (s3b[:, 1] == N)][0]
    print(f"  t0={t0:2d} N={N}: {r[2]*f:8.2f}   (drive 1 sigma at rho_RD = {r[5]*f:8.0f}; content at {r[6]:8.1f})")

# GW250114: delta f221 = 0.1 +- 0.3 (90%, 6 t_Mf); a free omega_221 absorbs the drive: delta f221 -> Re(iK/B_d)/Re w221
df = o["dfreq"]
print(f"\nGW250114: predicted delta f221 = {100*df:.3f}%; 90% interval [-0.2, 0.4] bounds the drive's frequency"
      f" quadrature at {0.2/abs(df) if df < 0 else 0.4/abs(df):.0f}x the prediction (one-sided),"
      f" {0.4/abs(df):.0f}x (two-sided |delta f221| < 0.4); damping quadrature unbounded.")
print(f"Stacking (SM, O5, rho_RD = 30, 100 events): Z = {0.672/f:.3f} (two modes), {0.0380/f:.4f} (five);"
      f" events for Z = 3: {1995*f**2:.0f} and {623316*f**2:.0f}")
