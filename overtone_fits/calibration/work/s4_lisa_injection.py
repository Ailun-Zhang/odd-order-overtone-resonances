"""S4: LISA injection-recovery of the drive (M_f,z = 1e6 M_sun, Robson+19 noise with 4-yr confusion; window 3-60 M_i).

Signals (rho_RD = SNR of the NR (2,2) waveform on [3,60] M_i, as in the SM):
  clean2 : A0 u0 + B_d u1 + K R               (exactly in the span of the two-mode regular-basis model)
  clean5 : sum_{n<=4} A_n u_n + C v            (8-tone CCE amplitudes truncated at n=4; in the span of the 5-mode model)
  nr     : the superrest CCE h22 of SXS:BBH:0305 itself (contains its own, unknown drive and all other content)
  nr+d   : nr + C v (the predicted drive injected on top; paired with nr, same noise)
Fits:
  F2K/F5K   : fixed Kerr frequencies, amplitudes of u_0..u_N plus the regular column R -> K-hat (linear, exact LS)
  F2w/F5w   : amplitudes of u_0..u_N with omega_221 free (nonlinear least squares) -> omega_221-hat
Also: Fisher errors with fixed frequencies and with remnant mass and spin free (real-parameter Fisher).
Usage: python s4_lisa_injection.py [z_name|re,im] [n_real]
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.optimize import least_squares
from common import (W, OMEGA_C, MF, BD, A0, Z_CASES, Whitener, drive_from_z, exp_col, regular_col, nr_cce, nr_r3,
                    eight_tone_amplitudes)

arg = sys.argv[1] if len(sys.argv) > 1 else "ratio"
z = Z_CASES[arg] if arg in Z_CASES else complex(*map(float, arg.split(",")))
NREAL = int(sys.argv[2]) if len(sys.argv) > 2 else 300
o = drive_from_z(z)
K3, C3 = o["K"], o["C"]
DWDCHI = np.array([0.43393254163517875 + 0.03636494995102273j, 0.463758523350562 + 0.11562451031239998j,
                   0.5109485400242587 + 0.2112087940448803j, 0.5498402699226395 + 0.3259617393399392j,
                   0.5503053060890951 + 0.4825597057158578j])
rng = np.random.default_rng(20261203)
STEP, LEN = 0.05, 65536
OUT = Path(__file__).resolve().parent

cce, _ = nr_cce()
amps8 = eight_tone_amplitudes()
wh = Whitener("LISA", t0=3.0, step=STEP, length=LEN)
tau = wh.tau
rho_unit = np.linalg.norm(wh(cce(wh.t)))
rho_unit_r3 = np.linalg.norm(wh(nr_r3()(wh.t)))
print(f"z = {z:.6f} (|z| = {abs(z):.4f}); K(+3M) = {K3:.6e}; iK/B_d = {o['shift']:.6e}; NR norm ratio CCE/extrapolated = "
      f"{rho_unit/rho_unit_r3:.5f}")

U = {n: wh(exp_col(W[n], tau)) for n in range(8)}
Rcol = wh(regular_col(tau))
V = wh(exp_col(OMEGA_C, tau))
TU1 = wh(tau * exp_col(W[1], tau))
sig = {"clean2": wh(A0 * exp_col(W[0], tau) + BD * exp_col(W[1], tau) + K3 * regular_col(tau)),
       "clean5": sum(U[n] * amps8[n] for n in range(5)) + C3 * V,
       "nr": wh(cce(wh.t))}
sig["nr+d"] = sig["nr"] + C3 * V


def design(cols):
    X = np.column_stack(cols)
    sc = np.linalg.norm(X, axis=0)
    Q, R = np.linalg.qr(X / sc, mode="reduced")
    invR = np.linalg.inv(R) / sc[:, None]
    return Q, invR


DES = {N: design([U[n] for n in range(N + 1)] + [Rcol]) for N in (1, 4)}
DEST = {N: design([U[n] for n in range(N + 1)] + [TU1]) for N in (1, 4)}


def kfit(y, N):
    Q, invR = DES[N]
    return (invR @ (Q.conj().T @ y))[-1]


def sigma_K(N):
    return np.linalg.norm(DES[N][1][-1, :])


# ---------------- Fisher: fixed frequencies vs remnant mass and spin free (real parameters)
def fisher_free_remnant(N, amps):
    cols = []
    for n in range(N + 1):
        cols += [U[n], 1j * U[n]]
    cols += [Rcol, 1j * Rcol]
    dlnM = sum(amps[n] * wh(1j * W[n] * tau * exp_col(W[n], tau)) for n in range(N + 1))
    dchi = sum(amps[n] * wh(-1j * tau * DWDCHI[n] * exp_col(W[n], tau)) for n in range(N + 1))
    J = np.column_stack(cols + [dlnM, dchi])
    F = (J.conj().T @ J).real
    cov = np.linalg.inv(F)
    k = 2 * (N + 1)
    return cov[k:k + 2, k:k + 2], cov[-2:, -2:]


print("\nFisher (unit rho_RD -> multiply by 1/rho): sigma_K per quadrature x rho, threshold rho for |K|/sigma = 1")
fisher_rows = []
for N, amps in [(1, np.array([A0, BD])), (4, amps8[:5])]:
    sK = sigma_K(N) * rho_unit
    covK, covMchi = fisher_free_remnant(N, amps)
    covK = covK * rho_unit ** 2
    kv = np.array([K3.real, K3.imag])
    chi2_fixed = (abs(K3) / sK) ** 2 * 2            # 2 real dof, circular
    chi2_free = kv @ np.linalg.solve(covK, kv)
    e = np.linalg.eigvalsh(covK)
    thr_fixed = sK / abs(K3)                        # |K|/sigma_per_quadrature = 1
    along = kv / np.linalg.norm(kv)
    s_along = np.sqrt(along @ covK @ along)
    thr_free = s_along / abs(K3)
    sM, sx = np.sqrt(np.diag(covMchi)) * rho_unit
    print(f" N={N}: sigma_K*rho fixed {sK:.4e}, free M,chi along K {s_along:.4e} (eig {np.sqrt(e[0]):.3e},"
          f" {np.sqrt(e[1]):.3e}); rho* fixed {thr_fixed:.1f}, free {thr_free:.1f} (x{thr_free/thr_fixed:.3f});"
          f" sigma_lnM*rho {sM:.3e}, sigma_chi*rho {sx:.3e}")
    fisher_rows.append((N, thr_fixed, thr_free, sK, s_along, sM, sx))
np.savetxt(OUT / "s4_fisher_remnant.txt", np.array(fisher_rows),
           header=f"N rho*_fixed rho*_freeMchi sigmaK_rho_fixed sigmaK_rho_free_along sigma_lnM_rho sigma_chi_rho; z={z}")


# ---------------- noiseless offsets
def free_fit(y, N, start):
    fixed = [U[n] for n in range(N + 1) if n != 1]

    def resid(p):
        u1 = wh(exp_col(complex(p[0], p[1]), tau))
        X = np.column_stack([u1] + fixed)
        a, *_ = np.linalg.lstsq(X, y, rcond=None)
        r = y - X @ a
        return np.concatenate([r.real, r.imag])

    s = least_squares(resid, [start.real, start.imag], x_scale=[1e-3, 1e-3], xtol=1e-10, ftol=1e-12, gtol=1e-12)
    return complex(*s.x)


noiseless = {}
for sname in ["clean2", "clean5", "nr", "nr+d"]:
    for N in (1, 4):
        noiseless[(sname, N, "K")] = kfit(sig[sname], N)
        noiseless[(sname, N, "w")] = free_fit(sig[sname], N, W[1])
print("\nNoiseless recovery (K-hat/K_inj and omega_221 offsets in % (freq, damping)):")
for sname in ["clean2", "clean5", "nr", "nr+d"]:
    for N in (1, 4):
        kk = noiseless[(sname, N, "K")] / K3
        dw = noiseless[(sname, N, "w")] - W[1]
        print(f" {sname:7s} N={N}: K-hat/K = {kk.real:+9.3f}{kk.imag:+9.3f}i | dw221 = "
              f"({100*dw.real/W[1].real:+7.3f}%, {100*dw.imag/W[1].imag:+7.3f}%)")
pair = {N: noiseless[("nr+d", N, "K")] - noiseless[("nr", N, "K")] for N in (1, 4)}
print(" paired K recovery (nr+d minus nr)/K:", {N: np.round(v / K3, 6) for N, v in pair.items()})

# ---------------- Monte Carlo
RHOS = [500, 1000, 4000, 10000]
t_start = time.time()
records = []
for rho in RHOS:
    scale = rho / rho_unit
    for i in range(NREAL):
        e = rng.standard_normal(len(V)) + 1j * rng.standard_normal(len(V))
        for sname in ["clean2", "clean5", "nr", "nr+d"]:
            y = sig[sname] * scale + e
            for N in (1, 4):
                if sname == "clean2" and N == 4:
                    continue
                if sname == "clean5" and N == 1:
                    continue
                kh = kfit(y, N) / scale
                rec = [rho, i, sname, N, kh.real, kh.imag]
                if i < NREAL // 3 or sname.startswith("clean"):   # nonlinear fits on a subset for nr signals
                    wf = free_fit(y, N, noiseless[(sname, N, "w")])
                    rec += [wf.real, wf.imag]
                else:
                    rec += [np.nan, np.nan]
                records.append(rec)
    print(f" rho={rho}: done ({time.time()-t_start:.0f} s)")

import csv
with open(OUT / f"s4_mc_{arg.replace(',', '_')}.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["rho", "real", "signal", "N", "Khat_re", "Khat_im", "w221_re", "w221_im"])
    w.writerows(records)

# ---------------- summary
arr = records
print("\nMC summary: signal N rho | mean K-hat/K | std(K-hat)/|K| per quadrature vs Fisher | P(|K-hat| > 3 sigma) |"
      " mean dw221 (%,%) | std dw221 per quadrature vs Fisher")
for sname, N in [("clean2", 1), ("clean5", 4), ("nr", 1), ("nr", 4), ("nr+d", 4)]:
    sK = sigma_K(N)
    for rho in RHOS:
        rows = [r for r in arr if r[0] == rho and r[2] == sname and r[3] == N]
        kh = np.array([complex(r[4], r[5]) for r in rows])
        scale = rho / rho_unit
        sig_fisher = sK / scale                     # per quadrature, in strain units at +3M frame
        m = kh.mean() / K3
        sd = np.sqrt(0.5 * np.mean(abs(kh - kh.mean()) ** 2)) / abs(K3)
        det3 = np.mean(abs(kh) / sig_fisher > 3.4393)    # chi^2_2 p < 0.0027 (3 sigma, two quadratures)
        cov2 = np.mean(abs(kh - K3) / sig_fisher < 2.4477)  # inside the 95% disk around the injected K
        wv = np.array([complex(r[6], r[7]) for r in rows if np.isfinite(r[6])])
        dw = wv - W[1]
        sdw = np.sqrt(0.5 * np.mean(abs(dw - dw.mean()) ** 2))
        print(f" {sname:7s} {N} {rho:6d} | {m.real:+8.3f}{m.imag:+8.3f}i | {sd:8.4f} vs {sig_fisher/abs(K3):8.4f} |"
              f" {det3:5.2f} cov95 {cov2:4.2f} | ({100*dw.mean().real/W[1].real:+7.3f}, {100*dw.mean().imag/W[1].imag:+7.3f}) |"
              f" {sdw:.3e} (n={len(wv)})")
