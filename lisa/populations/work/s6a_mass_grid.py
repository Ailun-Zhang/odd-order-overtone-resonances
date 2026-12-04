'populations S6a: (6,6) harmonic thresholds on a redshifted remnant-mass grid with the exact LISA A/E response (band 2e-5-1 Hz).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import os
import sys
from math import comb, factorial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
MASS = sys.argv[1] if len(sys.argv) > 1 else "1e6"
NSKY = int(sys.argv[2]) if len(sys.argv) > 2 else 12
os.environ["POPULATIONS_FBAND"] = "2e-5,1.0"
sys.argv = ["s2c", MASS, "1", "ky", "3:5:4", "70", "lisa"]
import numpy as np  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
import s2c_lisa_inclination as S  # noqa: E402
import lisa_response as lr  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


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
spl = {k: CubicSpline(P["t"], P[k]) for k in ("h66", "quad", "cub")}
Qc = complex(P["Q"])
g = S.Grid(3.0)
zero = 0 * g.t + 0j
col = lambda x: S.column_ffts(g, x, zero)
ser = {k: spl[k](g.t) for k in spl}
F_h66, F_NL, F_cub, F_qT = col(ser["h66"]), col(ser["quad"] + ser["cub"]), col(ser["cub"]), col(ser["quad"] / Qc)
Q66 = {}
for r in csv.DictReader(open((_RELEASE_ROOT / 'nr_product_test/harmonic_content') / "work" / "qnm_harmonic_content.csv")):
    if abs(float(r["chi"]) - 0.692085) < 1e-9:
        Q66[(int(r["l"]), int(r["m"]), int(r["n"]))] = complex(float(r["Re"]), float(r["Im"]))
F_lin = [col(np.exp(-1j * Q66[(6, 6, n)] * g.tau)) for n in range(4)] + [col(np.exp(-1j * Q66[(7, 6, 0)] * g.tau)),
                                                                          col(np.ones_like(g.tau) + 0j)]
data = S.column_ffts(g, S.H22(g.t + S.shift), S.H32(g.t + S.shift))
rng = np.random.default_rng(606)
sky = [(np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi)) for _ in range(NSKY)]
resp = [g.response(s) for s in sky]
rho_fo = np.sqrt(np.mean([np.linalg.norm(S.detector_vec(g, R, *S.hpx(data, S.ylm(0.0), 1.0))) ** 2 for R in resp]))
# ---- convention bridge to Bhagwat+22: FH pure 220 with A22 = 0.864 eta (M_f units), face-on, sky-rms
eta = 1.22 / 2.22 ** 2
ts = 20.0 + (np.arange(int(120 / S.STEP)) * S.STEP - 60.0)
taus = (ts - 20.0) / S.MF
s22 = 0.864 * eta * np.exp(-1j * S.W[0].real * taus) * np.exp(S.W[0].imag * np.abs(taus))


def ffts_from(series):
    Fq = np.conj(np.fft.fft(np.conj(series), S.LENGTH))
    return Fq[g.ip], Fq[g.im]


a, b = ffts_from(s22)
c_, d_ = ffts_from(S.P22[0] * s22)
fh = dict(p22=a, m22=b, p32=c_, m32=d_)
rho_B = np.sqrt(np.mean([np.linalg.norm(S.detector_vec(g, R, *S.hpx(fh, S.ylm(0.0), 1.0))) ** 2 for R in resp])) / np.sqrt(2)
cbr = rho_fo / rho_B
print(f"mass {float(MASS):.0e}: f220 = {S.W[0].real/(2*np.pi*float(MASS)*S.M_SUN_S)*1e3:.4g} mHz; bridge c = rho_ours/rho_Bhagwat = {cbr:.3f}")


def proj_out(x, cols):
    Qm, _ = np.linalg.qr(np.column_stack(cols), mode="reduced")
    return x - Qm @ (Qm.T @ x)


rows = []
print(" iota | medians of actual rho_RD [face-on-eq] for a / b / c3 / q3")
for inc in (20, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90):
    Y = y66(np.radians(inc))
    Y22 = S.ylm(np.radians(inc))
    acc = {k: [] for k in ("a", "b", "c3", "q3")}
    for j in range(NSKY):
        R = resp[j]
        rho = np.linalg.norm(S.detector_vec(g, R, *S.hpx(data, Y22, 1.0)))
        fo = rho / rho_fo
        lin_cols = []
        for cf in F_lin:
            lin_cols += S.real_cols(g, R, cf, Y)
        x_h66 = S.detector_vec(g, R, *S.hpx(F_h66, Y, 1.0))
        x_nl = proj_out(S.detector_vec(g, R, *S.hpx(F_NL, Y, 1.0)), lin_cols)
        cub_cols = S.real_cols(g, R, F_cub, Y)
        sig = {}
        for key, extra in (("c3", []), ("q3", S.real_cols(g, R, F_qT, Y))):
            X = np.column_stack(lin_cols + extra + cub_cols)
            sig[key] = np.sqrt(np.linalg.inv(X.T @ X)[-2, -2])
        thr = dict(a=5 * rho / np.linalg.norm(x_h66), b=5 * rho / np.linalg.norm(x_nl),
                   c3=3 * rho * sig["c3"], q3=3 * rho * sig["q3"])
        for k in thr:
            acc[k].append((thr[k], thr[k] / fo))
        rows.append(dict(mass=float(MASS), inc=inc, sky=j, rho_fo_ratio=fo, c_bridge=cbr, **{"thr_" + k: v for k, v in thr.items()}))
    print(f"  {inc:3d} | " + " | ".join(f"{np.median([x for x, _ in v]):8.0f} [{np.median([y for _, y in v]):8.0f}]"
                                     for v in acc.values()))
out = Path(__file__).resolve().parents[1] / "data" / (f"s6a_M{float(MASS):.0e}.csv" if os.environ.get("POPULATIONS_TAPER", "1.0") == "1.0" else f"tapertest_s6a_M{float(MASS):.0e}_tap{os.environ['POPULATIONS_TAPER']}.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("written", out)
