"""Estimate the detectability of the (6,6) strain harmonic in an SXS:BBH:0305-like ringdown."""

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
MASS = sys.argv[1] if len(sys.argv) > 1 else "1e6"
NSKY = int(sys.argv[2]) if len(sys.argv) > 2 else 16
RESP_ARG = sys.argv[3] if len(sys.argv) > 3 else "lisa"
sys.argv = ["s2c", MASS, "1", "ky", "3:5:4", "70", RESP_ARG]
import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
import s2c_lisa_inclination as S  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
from math import comb, factorial  # noqa: E402


def swsh(s, l, m, theta):
    pref = (-1) ** m * np.sqrt(factorial(l + m) * factorial(l - m) * (2 * l + 1) /
                               (4 * np.pi * factorial(l + s) * factorial(l - s)))
    tot = 0.0
    for r_ in range(0, l - s + 1):
        k = r_ + s - m
        if 0 <= k <= l + s:
            tot += comb(l - s, r_) * comb(l + s, k) * (-1) ** (l - r_ - s) * \
                np.cos(theta / 2) ** (2 * r_ + s - m) * np.sin(theta / 2) ** (2 * l - 2 * r_ - s + m)
    return pref * tot


def y66(iota):
    return (swsh(-2, 6, 6, iota), 0.0, swsh(-2, 6, 6, np.pi - iota), 0.0)


P = np.load((_RELEASE_ROOT / 'nr_product_test/harmonic_content') / "work" / "h66_pieces_0305.npz")
tp = P["t"]
print(f"pieces: t in [{tp[0]:.1f}, {tp[-1]:.1f}] M_i; Z66 = {complex(P['Z66']):.5f}; Q = {complex(P['Q']):.4f}; "
      f"peak |h22| at t = {tp[np.argmax(abs(P['h22']))]:.3f}")
spl = {k: CubicSpline(tp, P[k]) for k in ("h66", "lin", "quad", "cub", "h22")}
Qc = complex(P["Q"])
g = S.Grid(3.0)
tt = g.t
ser = {k: spl[k](tt) for k in spl}
zero = 0 * tt + 0j
col = lambda x: S.column_ffts(g, x, zero)
F_h66, F_NL, F_cub, F_quadT = col(ser["h66"]), col(ser["quad"] + ser["cub"]), col(ser["cub"]), col(ser["quad"] / Qc)
Q66 = {}
for r in csv.DictReader(open((_RELEASE_ROOT / 'nr_product_test/harmonic_content') / "work" / "qnm_harmonic_content.csv")):
    if abs(float(r["chi"]) - 0.692085) < 1e-9:
        Q66[(int(r["l"]), int(r["m"]), int(r["n"]))] = complex(float(r["Re"]), float(r["Im"]))
tau = g.tau
F_lin = [col(np.exp(-1j * Q66[(6, 6, n)] * tau)) for n in range(4)] + [col(np.exp(-1j * Q66[(7, 6, 0)] * tau)),
                                                                        col(np.ones_like(tau) + 0j)]
data3 = S.column_ffts(g, S.H22(g.t + S.shift), S.H32(g.t + S.shift))
rng = np.random.default_rng(66)
sky = [(np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi)) for _ in range(NSKY)]
resp = [g.response(s) for s in sky]
rho_fo = np.sqrt(np.mean([np.linalg.norm(S.detector_vec(g, R, *S.hpx(data3, S.ylm(0.0), 1.0))) ** 2 for R in resp]))


def proj_out(x, cols):
    Qm, _ = np.linalg.qr(np.column_stack(cols), mode="reduced")
    return x - Qm @ (Qm.T @ x)


print(f"\nmass {float(MASS):.0e} Msun, response {RESP_ARG}; thresholds = actual rho_RD [face-on-eq], medians over {NSKY} draws")
print(" iota | (a) h66 SNR 5   | (b) NL perp SNR 5 | (c) Z66 1-sigma, quad fixed | (c') Z66 1-sigma, quad free")
rows = []
for inc in (40, 50, 60, 70, 75, 80, 90):
    Y = y66(np.radians(inc))
    Y22 = S.ylm(np.radians(inc))
    acc = {k: ([], []) for k in ("a", "b", "c", "c2")}
    for j in range(NSKY):
        R = resp[j]
        rho = np.linalg.norm(S.detector_vec(g, R, *S.hpx(data3, Y22, 1.0)))
        fo = rho / rho_fo
        lin_cols = []
        for cf in F_lin:
            lin_cols += S.real_cols(g, R, cf, Y)
        x_h66 = S.detector_vec(g, R, *S.hpx(F_h66, Y, 1.0))
        x_nl = proj_out(S.detector_vec(g, R, *S.hpx(F_NL, Y, 1.0)), lin_cols)
        # cubic coefficient: complex amplitude of the template h22^3 (the column 'cub' already includes Z66)
        cub_cols = S.real_cols(g, R, F_cub, Y)       # coefficient kappa_cub, GR = 1
        quad_cols = S.real_cols(g, R, F_quadT, Y)
        res = {}
        for key, extra in (("c", []), ("c2", quad_cols)):
            X = np.column_stack(lin_cols + extra + cub_cols)
            C = np.linalg.inv(X.T @ X)
            sig = np.sqrt(C[-2, -2])                  # along the real axis (kappa_cub = 1 + 0i)
            res[key] = sig
        thr = {"a": 5 * rho / np.linalg.norm(x_h66), "b": 5 * rho / np.linalg.norm(x_nl),
               "c": rho * res["c"], "c2": rho * res["c2"]}
        for k in thr:
            acc[k][0].append(thr[k])
            acc[k][1].append(thr[k] / fo)
        rows.append(dict(inc=inc, sky=j, rho=rho, rho_fo_ratio=fo, **{"thr_" + k: v for k, v in thr.items()}))
    m = np.median
    print(f"  {inc:3d} | " + " | ".join(f"{m(a):8.0f} [{m(b):7.0f}]" for a, b in acc.values()))
out = Path(__file__).resolve().parents[1] / "data" / f"s5b_h66nr_{RESP_ARG}_M{float(MASS):.0e}_n{NSKY}.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("written", out)
