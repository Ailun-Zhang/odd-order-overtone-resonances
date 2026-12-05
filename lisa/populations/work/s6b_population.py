'populations S6b-2: event-by-event LISA rates for the (6,6) harmonic criteria from the public Barausse catalogs.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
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
sys.stdout.reconfigure(encoding="utf-8")
C_MPC_YR = 299792.458 * 3.15576e7 / 3.0856776e19
H0, OM = 67.74, 0.3089
zg = np.linspace(0, 30, 30001)
Ez = np.sqrt(OM * (1 + zg) ** 3 + 1 - OM)
dc = np.concatenate([[0], np.cumsum(0.5 * (1 / Ez[1:] + 1 / Ez[:-1]) * np.diff(zg))]) * 299792.458 / H0   # Mpc
DL = lambda z: np.interp(z, zg, dc) * (1 + z)
# absolute SNR normalization
ab = list(csv.DictReader(open(TRACK / "data" / "s6b_abs_snr.csv")))
lMz = np.log10([float(r["Mz"]) for r in ab])
lrho = np.log10([float(r["rho_ours_1Gpc"]) for r in ab])
rho1 = lambda Mz: 10 ** np.interp(np.log10(Mz), lMz, lrho, left=-np.inf, right=-np.inf)
# Yi+24-like check: pure 220 from 12 M_f after the peak with the NR amplitude |A0(12 M_f)| = 0.350 (0305), FH, face-on,
# sky-rms, then rms over inclination (/1.58): scale the Bhagwat-convention column (A22 = 0.216 at eta = 0.25)
lrB = np.log10([float(r["rho_B_eta025_1Gpc"]) for r in ab])
rhoYi1 = lambda Mz: (0.350 / 0.216) / 1.58 * 10 ** np.interp(np.log10(Mz), lMz, lrB, left=-np.inf, right=-np.inf)
# thresholds on the mass grid
MG = []
TH = {}
for p in sorted((TRACK / "data").glob("s6a_M*.csv")):
    rows = list(csv.DictReader(open(p)))
    M = float(rows[0]["mass"])
    incs = sorted({float(r["inc"]) for r in rows})
    cosg = np.cos(np.radians(incs))
    # isotropic weights over cos(iota) in [0, 1] by trapezoid on the inclination grid; iota < 20 deg -> no (6,6) signal
    cnodes = np.append(cosg, 1.0)
    order = np.argsort(cnodes)
    wnode = np.zeros(len(cnodes))
    cs = cnodes[order]
    wt = np.zeros(len(cs))
    wt[:-1] += 0.5 * np.diff(cs)
    wt[1:] += 0.5 * np.diff(cs)
    wnode[order] = wt
    wnode[-1] += np.cos(np.radians(90)) * 0                  # cos(90) = 0 lower end already included
    per = {}
    for k in ("a", "b", "c3", "q3"):
        vals, wts = [], []
        for i, inc in enumerate(incs):
            sel = [r for r in rows if float(r["inc"]) == inc]
            for r in sel:
                vals.append(float(r["thr_" + k]) / float(r["rho_fo_ratio"]))
                wts.append(wnode[i] / len(sel))
        vals = np.array(vals)
        wts = np.array(wts)
        o = np.argsort(vals)
        per[k] = (vals[o], np.cumsum(wts[o]))                # P(T <= x) = cum weight up to x (total <= 1 - w(iota<20))
    MG.append(M)
    TH[M] = per
MG = np.array(sorted(MG))
print(f"[{LABEL}] threshold grid masses: {', '.join(f'{m:.0e}' for m in MG)}")
ETA0 = 1.22 / 2.22 ** 2
QN = np.log([1.0, 1.22, 4.0])
GA = [0.95, 1.0, 3.3]
GC = [1.13, 1.0, 0.44]


def eta_q(q):
    return q / (1 + q) ** 2


import os
TSCALE = float(os.environ.get("POPULATIONS_TSCALE", "1.0"))          # bracket: global scale of all (6,6) thresholds
NOQBOOST = os.environ.get("POPULATIONS_NOQBOOST", "0") == "1"       # bracket: no enhancement of the whole h66 for q > 1.22


def g_a(q):
    if NOQBOOST:
        return np.interp(np.log(np.clip(q, 1, None)), QN, [0.95, 1.0, 1.0])
    return np.interp(np.log(np.clip(q, 1, None)), QN, GA)


def g_c(q):
    base = np.interp(np.log(np.clip(q, 1, 4)), QN, GC)
    return np.where(q > 4, base * (eta_q(q) / eta_q(4.0)) ** 2, base)


MZMAX = float(os.environ.get("POPULATIONS_MZMAX", "6e7"))          # above: f220 < ~0.3 mHz, window leakage dominates (S6a)


def p_grid(j, k, xv):
    v, cw = TH[MG[j]][k]
    pos = np.searchsorted(v, xv, side="right")
    return np.where(pos > 0, cw[np.clip(pos - 1, 0, None)], 0.0)


def pdet(Mz, x):
    """P(T_k <= x) with linear interpolation in log10 M between neighbouring grid masses (clamped at the ends);
    events above MZMAX get 0 (not trusted)."""
    lm = np.log10(MG)
    lz = np.clip(np.log10(Mz), lm[0], lm[-1])
    j = np.clip(np.searchsorted(lm, lz) - 1, 0, len(lm) - 2)
    wgt = (lz - lm[j]) / (lm[j + 1] - lm[j])
    out = {}
    for k in ("a", "b", "c3", "q3"):
        res = np.zeros(len(Mz))
        for jj in range(len(lm) - 1):
            sel = j == jj
            if not np.any(sel):
                continue
            res[sel] = (1 - wgt[sel]) * p_grid(jj, k, x[k][sel]) + wgt[sel] * p_grid(jj + 1, k, x[k][sel])
        out[k] = np.where(Mz <= MZMAX, res, 0.0)
    return out


acc = {key: 0.0 for key in ["n_all", "rho1e3", "rho1e4", "yi_rho22gt8"] + [f"{k}{s}" for k in ("a", "b", "c3", "q3") for s in ("", "_q2")]}
acc.update(boundary_events=0,boundary_harmonic=0.,boundary_cubic=0.)
mass_hist = {k: np.zeros(8) for k in ("a", "c3")}
mbins = np.logspace(4, 9, 9)
nrows = 0
for chunk in pd.read_csv(CAT, sep=r"\s+", header=None, usecols=[0, 1, 2, 9, 10, 22], compression="bz2",
                         chunksize=1_000_000, comment="#", engine="c"):
    z = chunk[0].to_numpy(float)
    m1 = chunk[1].to_numpy(float)
    m2 = chunk[2].to_numpy(float)
    mfin = chunk[10].to_numpy(float)
    W = chunk[22].to_numpy(float)
    nrows += len(z)
    dl = DL(z)
    r = 4 * np.pi * C_MPC_YR * W * dl ** 2 / (1 + z) ** 2
    q = np.maximum(m1, m2) / np.maximum(np.minimum(m1, m2), 1e-30)
    Mz = (1 + z) * mfin
    rho_fo = rho1(Mz) * (1000.0 / dl) * eta_q(q) / ETA0
    acc["n_all"] += r.sum()
    acc["rho1e3"] += r[rho_fo >= 1e3].sum()
    acc["rho1e4"] += r[rho_fo >= 1e4].sum()
    rho_yi = rhoYi1(Mz) * (1000.0 / dl) * eta_q(q) / 0.25
    acc["yi_rho22gt8"] += r[(rho_yi > 8) & (q < 10)].sum()
    keep = rho_fo >= 20                                       # thresholds are >~ 50 everywhere
    if not np.any(keep):
        continue
    Mzk, qk, rk, rhok = Mz[keep], q[keep], r[keep], rho_fo[keep]
    x = {k_: v_ / TSCALE for k_, v_ in {"a": rhok * g_a(qk), "b": rhok * g_a(qk), "c3": rhok * g_c(qk),
                                      "q3": rhok * g_c(qk)}.items()}
    P = pdet(Mzk, x)
    near = qk <= float(os.environ.get("POPULATIONS_QNEAR", "2.0"))
    boundary = qk == float(os.environ.get("POPULATIONS_QNEAR", "2.0"))
    acc["boundary_events"] += int(boundary.sum())
    acc["boundary_harmonic"] += (rk[boundary]*P["a"][boundary]).sum()
    acc["boundary_cubic"] += (rk[boundary]*P["c3"][boundary]).sum()
    for k in P:
        acc[k] += (rk * P[k]).sum()
        acc[k + "_q2"] += (rk * P[k] * near).sum()
    for k in ("a", "c3"):
        h, _ = np.histogram(Mzk, bins=mbins, weights=rk * P[k])
        mass_hist[k] += h
print(f"[{LABEL}] rows {nrows}; total merger rate {acc['n_all']:.4g}/yr; N(rho_fo >= 1e3) {acc['rho1e3']:.4g}/yr,"
      f" N(rho_fo >= 1e4) {acc['rho1e4']:.4g}/yr (our convention, face-on, sky-rms); Yi+24-like N(rho22 > 8, q < 10) per 4 yr"
      f" = {4*acc['yi_rho22gt8']:.4g}")
print(f"[{LABEL}] (6,6) per yr, isotropic orientation [q <= {os.environ.get('POPULATIONS_QNEAR','2.0')}]: a (whole h66 SNR 5) {acc['a']:.4g} [{acc['a_q2']:.4g}];"
      f" b (NL part SNR 5) {acc['b']:.4g} [{acc['b_q2']:.4g}]; c3 (Z66 3 sigma, quad fixed) {acc['c3']:.4g} [{acc['c3_q2']:.4g}];"
      f" q3 (quad free) {acc['q3']:.4g} [{acc['q3_q2']:.4g}]")
for k in ("a", "c3"):
    tot = mass_hist[k].sum()
    if tot > 0:
        print(f"[{LABEL}] M_z distribution of {k}-detections: " + ", ".join(
            f"{mbins[i]:.0e}-{mbins[i+1]:.0e}: {mass_hist[k][i]/tot:.2f}" for i in range(8) if mass_hist[k][i] > 0.005 * tot))
output_file=Path(os.environ.get("POPULATIONS_RESULT",str(TRACK.parents[1]/"generated/lisa/population_results.csv")))
output_file.parent.mkdir(parents=True,exist_ok=True)
with open(output_file, "a", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow([LABEL, TSCALE, int(NOQBOOST)] + [f"{k}={acc[k]:.6g}" for k in sorted(acc)])
