"populations S7: LISA event rates for the resonant drive (00c0, mixed's direct chi* coupling) with the S6 event-by-event pipeline."

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

TRACK = Path(__file__).resolve().parents[1]
if len(sys.argv) < 2:
    raise SystemExit("Supply a downloaded population .dat.bz2 file. Run python fetch_data.py catalogs from the release root.")
CAT = Path(sys.argv[1])
if not CAT.is_file():
    raise SystemExit(f"Missing {CAT}. Run python fetch_data.py catalogs from the release root.")
LABEL = sys.argv[2] if len(sys.argv) > 2 else CAT.stem
TSCALE = float(os.environ.get("POPULATIONS_TSCALE", "1.0"))
sys.stdout.reconfigure(encoding="utf-8")
C_MPC_YR = 299792.458 * 3.15576e7 / 3.0856776e19
zg = np.linspace(0, 30, 30001)
Ez = np.sqrt(0.3089 * (1 + zg) ** 3 + 0.6911)
dc = np.concatenate([[0], np.cumsum(0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zg))]) * 299792.458 / 67.74
DL = lambda z: np.interp(z, zg, dc) * (1 + z)
ab = list(csv.DictReader(open(TRACK / "data" / "s6b_abs_snr.csv")))
lMz = np.log10([float(r["Mz"]) for r in ab])
lrho = np.log10([float(r["rho_ours_1Gpc"]) for r in ab])
rho1 = lambda Mz: 10 ** np.interp(np.log10(Mz), lMz, lrho, left=-np.inf, right=-np.inf)
ETA0 = 1.22 / 2.22 ** 2
H22_THR = 516.0

# ---- threshold distributions on the mass grid: for each criterion, sorted face-on-equivalent thresholds with weights
MG, TH = [], {}
for p in TRACK.glob("data/s7_drive_M*.csv"):
    rows = list(csv.DictReader(open(p)))
    if not rows:
        continue
    M = float(p.stem.split("_M")[1])
    incs = sorted({float(r["inc"]) for r in rows})
    cosg = np.cos(np.radians(incs))
    o = np.argsort(cosg)
    cs = cosg[o]
    wt = np.zeros(len(cs))
    wt[:-1] += 0.5 * np.diff(cs)
    wt[1:] += 0.5 * np.diff(cs)
    wnode = np.zeros(len(cs))
    wnode[o] = wt                                   # trapezoid weights on cos(iota) in [0, 1] (grid includes 0 and 90 deg)
    per = {}
    for key, test, n32 in (("D4", "00c0", 4), ("D3", "00c0", 3), ("F4", "fam", 4), ("H", "00c0", 4)):
        vals, wts = [], []
        for i, inc in enumerate(incs):
            sel = [r for r in rows if float(r["inc"]) == inc and r["test"] == test and int(r["n32"]) == n32]
            for r in sel:
                fo = float(r["rho_fo_ratio"])
                v = H22_THR / fo if key == "H" else float(r["rho_star"]) / fo
                vals.append(v)
                wts.append(wnode[i] / len(sel))
        vals, wts = np.array(vals), np.array(wts)
        oo = np.argsort(vals)
        per[key] = (vals[oo], np.cumsum(wts[oo]))
    MG.append(M)
    TH[M] = per
MG = np.array(sorted(MG))
lm = np.log10(MG)


def p_grid(j, key, xv):
    v, cw = TH[MG[j]][key]
    pos = np.searchsorted(v, xv, side="right")
    return np.where(pos > 0, cw[np.clip(pos - 1, 0, None)], 0.0)


def pdet(Mz, xv, key):
    lz = np.clip(np.log10(Mz), lm[0], lm[-1])
    j = np.clip(np.searchsorted(lm, lz) - 1, 0, len(lm) - 2)
    w = (lz - lm[j]) / (lm[j + 1] - lm[j])
    res = np.zeros(len(Mz))
    for jj in range(len(lm) - 1):
        s = j == jj
        if np.any(s):
            res[s] = (1 - w[s]) * p_grid(jj, key, xv[s]) + w[s] * p_grid(jj + 1, key, xv[s])
    return np.where(Mz <= 6e7, res, 0.0)


KEYS = [f"{c}_{k}sig{q}" for c in ("D4", "D3", "F4", "H") for k in (1, 3) for q in ("", "_q15")]
acc = {k: 0.0 for k in KEYS}
acc["n_all"] = 0.0
mhist = np.zeros(8)
mbins = np.logspace(4, 9, 9)
for ch in pd.read_csv(CAT, sep=r"\s+", header=None, usecols=[0, 1, 2, 10, 22], compression="bz2", chunksize=1_000_000):
    z, m1, m2, mf, W = (ch[k].to_numpy(float) for k in (0, 1, 2, 10, 22))
    dl = DL(z)
    r = 4 * np.pi * C_MPC_YR * W * dl ** 2 / (1 + z) ** 2
    acc["n_all"] += r.sum()
    eta = m1 * m2 / (m1 + m2) ** 2
    q = np.maximum(m1, m2) / np.maximum(np.minimum(m1, m2), 1e-30)
    Mz = (1 + z) * mf
    rho_fo = rho1(Mz) * (1000.0 / dl) * eta / ETA0
    keep = rho_fo >= 30
    if not np.any(keep):
        continue
    Mzk, rk, rhok, etak, near = Mz[keep], r[keep], rho_fo[keep], eta[keep], q[keep] <= 1.5
    xdrive = rhok * (etak / ETA0) ** 2 / TSCALE
    for c in ("D4", "D3", "F4", "H"):
        for k in (1, 3):
            P = pdet(Mzk, xdrive / k, c)
            acc[f"{c}_{k}sig"] += (rk * P).sum()
            acc[f"{c}_{k}sig_q15"] += (rk * P * near).sum()
            if c == "D4" and k == 1:
                h, _ = np.histogram(Mzk, bins=mbins, weights=rk * P)
                mhist += h
print(f"[{LABEL}] TSCALE {TSCALE}; grid masses {', '.join(f'{m:.0e}' for m in MG)}; merger rate {acc['n_all']:.4g}/yr")
for c, lab in (("D4", "00c0 drive, two polarizations, n32=4"), ("D3", "00c0 drive, n32=3"), ("F4", "family kappa, n32=4"),
               ("H", "h22-only two-mode in isolation (516)")):
    print(f"[{LABEL}] {lab:40s}: 1 sigma {acc[c+'_1sig']:.3g}/yr (q<=1.5 {acc[c+'_1sig_q15']:.3g}); 3 sigma {acc[c+'_3sig']:.3g}/yr"
          f" (q<=1.5 {acc[c+'_3sig_q15']:.3g})")
tot = mhist.sum()
if tot > 0:
    print(f"[{LABEL}] M_z distribution of D4 1-sigma events: " + ", ".join(
        f"{mbins[i]:.0e}-{mbins[i+1]:.0e}: {mhist[i]/tot:.2f}" for i in range(8) if mhist[i] > 0.005 * tot))
