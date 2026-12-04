'populations S5: detectability of the same-sign cubic tone (2,2,0)^3 in the (6,6) harmonic (a separate spectral line).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
from math import comb, factorial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
MASS = sys.argv[1] if len(sys.argv) > 1 else "1e6"
NSKY = int(sys.argv[2]) if len(sys.argv) > 2 else 32
RESP_ARG = sys.argv[3] if len(sys.argv) > 3 else "lisa"
T0 = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0
sys.argv = ["s2c", MASS, "1", "ky", "3:5:4", "70", RESP_ARG]
import numpy as np  # noqa: E402
import s2c_lisa_inclination as S  # noqa: E402
from common import A0  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
Z66 = 0.0403443 - 0.0065340j
Q = {}
for r in csv.DictReader(open((_RELEASE_ROOT / 'nr_product_test/harmonic_content') / "work" / "qnm_harmonic_content.csv")):
    if abs(float(r["chi"]) - 0.692085) < 1e-9:
        Q[(int(r["l"]), int(r["m"]), int(r["n"]))] = complex(float(r["Re"]), float(r["Im"]))
W220, W440 = S.W[0], Q[(4, 4, 0)]
OM66 = 3 * W220
print(f"3 w220 = {OM66:.5f}; (6,6,0..2) = {Q[(6,6,0)]:.5f}, {Q[(6,6,1)]:.5f}, {Q[(6,6,2)]:.5f}; w220+w440 = {W220+W440:.5f}")


def swsh(s, l, m, theta):
    """Spin-weighted spherical harmonic sY_lm(theta, 0) (Goldberg et al. 1967 explicit sum)."""
    pref = (-1) ** m * np.sqrt(factorial(l + m) * factorial(l - m) * (2 * l + 1) /
                               (4 * np.pi * factorial(l + s) * factorial(l - s)))
    tot = 0.0
    for r_ in range(0, l - s + 1):
        k = r_ + s - m
        if k < 0 or k > l + s:
            continue
        tot += comb(l - s, r_) * comb(l + s, k) * (-1) ** (l - r_ - s) * \
            np.cos(theta / 2) ** (2 * r_ + s - m) * np.sin(theta / 2) ** (2 * l - 2 * r_ - s + m)
    return pref * tot


# check against s2c's l = 2, 3 harmonics (up to an overall sign convention)
for th in (0.3, 1.1):
    y = S.ylm(th)
    print(f"check Y22 {abs(swsh(-2, 2, 2, th)):.6f} vs {abs(y[0]):.6f}; Y32 {abs(swsh(-2, 3, 2, th)):.6f} vs {abs(y[1]):.6f}")


def y66(iota):
    a = swsh(-2, 6, 6, iota)
    b = swsh(-2, 6, 6, np.pi - iota)              # Y_{6,-6}(iota) = (-1)^6 Y_66(pi - iota)
    return (a, 0.0, b, 0.0)


g = S.Grid(T0)
g3 = S.Grid(3.0)
tau, tau3 = g.tau, g.tau_from(3.0) if hasattr(g, "tau_from") else (g.t - 3.0) / S.MF
tau3 = (g.t - 3.0) / S.MF
tone = S.column_ffts(g, Z66 * A0 ** 3 * np.exp(-1j * OM66 * tau3), 0 * tau)
free = [S.column_ffts(g, np.exp(-1j * Q[(6, 6, n)] * tau), 0 * tau) for n in range(3)]
free.append(S.column_ffts(g, np.exp(-1j * (W220 + W440) * tau), 0 * tau))
data3 = S.column_ffts(g3, S.H22(g3.t + S.shift), S.H32(g3.t + S.shift))
rng = np.random.default_rng(66)
sky = [(np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi)) for _ in range(NSKY)]
resp3 = [g3.response(s) for s in sky]
resp = [g.response(s) for s in sky]
rho_fo = np.sqrt(np.mean([np.linalg.norm(S.detector_vec(g3, R, *S.hpx(data3, S.ylm(0.0), 1.0))) ** 2 for R in resp3]))
print(f"\nmass {float(MASS):.0e} Msun, response {RESP_ARG}, t0 = {T0} M_i, |Z66| = {abs(Z66):.4f}; f(3 w220) = "
      f"{3*W220.real/(2*np.pi*float(MASS)*S.M_SUN_S):.4g} Hz")
SETS = {"none": [], "660": [0], "660+Q": [0, 3], "660+661+Q": [0, 1, 3], "660-662+Q": [0, 1, 2, 3]}
print(" iota | median thresholds rho_RD* (actual) for tone SNR 8 (none) or 5 orthogonal to the free set; [face-on-eq]")
print("      | " + " | ".join(f"{k:>16s}" for k in SETS))
rows = []
for inc in (20, 40, 50, 60, 70, 80, 90):
    Y66 = y66(np.radians(inc))
    Y22 = S.ylm(np.radians(inc))
    res = {k: ([], []) for k in SETS}
    for j in range(NSKY):
        rho = np.linalg.norm(S.detector_vec(g3, resp3[j], *S.hpx(data3, Y22, 1.0)))
        x = S.detector_vec(g, resp[j], *S.hpx(tone, Y66, 1.0))
        rec = dict(inc=inc, sky=j, rho=rho, rho_fo_ratio=rho / rho_fo)
        for k, idx in SETS.items():
            if idx:
                cols = []
                for i in idx:
                    cols += S.real_cols(g, resp[j], free[i], Y66)
                Qm, _ = np.linalg.qr(np.column_stack(cols), mode="reduced")
                xp = x - Qm @ (Qm.T @ x)
            else:
                xp = x
            fk = np.linalg.norm(xp) / rho
            thr = (8 if not idx else 5) / fk
            res[k][0].append(thr)
            res[k][1].append(thr / (rho / rho_fo))
            rec["f_" + k] = fk
        rows.append(rec)
    print(f"  {inc:3d} | " + " | ".join(f"{np.median(a):7.0f} [{np.median(b):6.0f}]" for a, b in res.values()))
out = Path(__file__).resolve().parents[1] / "data" / f"s5_cubic66_{RESP_ARG}_M{float(MASS):.0e}_t0{T0:g}_n{NSKY}.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("written", out)
