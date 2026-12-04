'populations S2c: drive (00c0) and family thresholds versus inclination with the static LISA A/E response (lisa_response.py).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.interpolate import CubicSpline
from family import channels, transport, joint_col, ROOT
import lisa_response as lr

sys.path.insert(0, str((_RELEASE_ROOT / 'overtone_fits/calibration') / "work"))
from common import W, CHI, MF, CALIBRATION_DATA, M_SUN_S, exp_col, taper_window  # noqa: E402
from mixing import mixing  # noqa: E402

MASS = float(sys.argv[1]) if len(sys.argv) > 1 else 1e6
NSKY = int(sys.argv[2]) if len(sys.argv) > 2 else 64
PQ = sys.argv[3] if len(sys.argv) > 3 else "ky"
CONF = ([tuple(int(x) for x in c.split(":")) for c in sys.argv[4].split(",")] if len(sys.argv) > 4
        else [(3, 5, 3), (3, 5, 4), (3, 5, 5), (4, 5, 4), (6, 5, 4)])
INCS = [float(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0, 20, 40, 50, 60, 70, 80, 90]
RESP = sys.argv[6] if len(sys.argv) > 6 else "lisa"   # "lisa" (A/E response) or "ideal" (h+ and hx, Robson weight)
import os
STEP, LENGTH, TEND = 0.025, 262144, 60.0
TAPER = float(os.environ.get("POPULATIONS_TAPER", "1.0"))        # start/end taper width [M_i] (test override)

DIRECT = os.environ.get("POPULATIONS_DIRECT", "0") == "1"     # use mixed/benchmark direct couplings (family.direct_values)
from family import direct_values  # noqa: E402
CH = channels("ratio", "split", direct_values() if DIRECT else None)
if DIRECT:
    print("direct couplings:", {q: (c["source"], round(c["Z22"].real, 6), round(c["Z22"].imag, 6), round(c["pQ3"].real, 4),
                                    round(c["pQ3"].imag, 4)) for q, c in CH.items() if c["source"].startswith("direct")})
if PQ == "nrpq":                                  # calibration's NR-preferred 00c0 angular pattern (for z_ratio)
    CH["00c0"]["pQ3"] = 0.113 - 0.104j
WK = (_RELEASE_ROOT / 'overtone_fits/calibration') / "work"
variant = "Lev6_R0267_SR"
an = np.load(CALIBRATION_DATA / f"analysis_0305_{variant}.npz")
raw = np.load(CALIBRATION_DATA / "waveforms" / f"0305_{variant}.npz")
shift, rot = float(an["corrected_peak_minus_native_M"]), complex(an["phase_to_ky"])
H22 = CubicSpline(raw["t"], raw["h22"] * rot)
H32 = CubicSpline(raw["t"], raw["h32"] * rot)
aux = list(csv.DictReader(open(WK / "qnm_aux.csv", encoding="utf-8")))
M32 = sorted([(int(r["n"]), complex(float(r["w_h_re"]), float(r["w_h_im"]))) for r in aux if int(r["ell"]) == 3])
M32 = [w for _, w in M32]
P22 = [mixing(2, 2, CHI * W[n])[3] for n in range(8)]
P32 = [mixing(3, 2, CHI * w)[2] for w in M32]


def ylm(iota):
    c = np.cos(iota)
    return (np.sqrt(5 / (64 * np.pi)) * (1 + c) ** 2, np.sqrt(7 / (64 * np.pi)) * (1 + c) ** 2 * (3 * c - 2),
            np.sqrt(5 / (64 * np.pi)) * (1 - c) ** 2, np.sqrt(7 / (64 * np.pi)) * (1 - c) ** 2 * (3 * c + 2))


class Grid:
    """Time grid on [t0, 60] M_i and the FFT bins used (f > 0 in the LISA band) with their mirrored -f bins."""

    def __init__(self, t0):
        self.t0 = t0
        self.t = t0 + np.arange(round((TEND - t0) / STEP) + 1) * STEP
        self.tau = (self.t - t0) / MF
        self.tap = taper_window(self.t - t0, TEND - t0, TAPER)
        fh = np.fft.fftfreq(LENGTH, STEP / MF)
        fz = fh / (MASS * M_SUN_S)
        lo, hi = (5.0, 4096.0) if RESP in ("et", "ce") else tuple(float(x) for x in os.environ.get("POPULATIONS_FBAND", "1e-4,0.3").split(","))
        self.ip = np.where((fz >= lo) & (fz <= hi))[0]
        self.im = (LENGTH - self.ip) % LENGTH
        self.f = fz[self.ip]
        df = abs(fz[1] - fz[0])
        if RESP in ("et", "ce"):                        # ET-D (two LW channels) or CE40 (one L, LW), calibration curves
            from common import detector_weight
            self.wf = np.sqrt(4 * df * detector_weight("ET-D" if RESP == "et" else "CE", self.f))
            return
        S = lr.noise_AE(self.f)
        Ravg = lr.averaged_response(self.f, nsky=300, seed=11)
        norm = np.interp(np.log(3e-3), np.log(self.f), S / Ravg / lr.robson_sn(self.f, confusion=False)) \
            if self.f[0] < 3e-3 else 1.97514
        S = S + lr.robson_confusion(self.f) * Ravg * norm
        self.wf = np.sqrt(4 * df / S)                   # whitening weight per bin (same for A and E)
        if RESP == "ideal":                             # ideal two-polarization detector with Robson's averaged S_n
            self.wf = np.sqrt(4 * df / lr.robson_sn(self.f, confusion=True))

    def response(self, s):
        if RESP in ("et", "ce"):                        # ET triangle (two 90-deg LW detectors at 45 deg) or CE (one)
            th, ph, ps = s                              # (sin 60 factor and 3/2 combination absorbed in the overall SNR)
            c = np.cos(th)
            out = []
            for phi_d in (ph, ph - np.pi / 4):
                fp = 0.5 * (1 + c ** 2) * np.cos(2 * phi_d) * np.cos(2 * ps) - c * np.sin(2 * phi_d) * np.sin(2 * ps)
                fx = 0.5 * (1 + c ** 2) * np.cos(2 * phi_d) * np.sin(2 * ps) + c * np.sin(2 * phi_d) * np.cos(2 * ps)
                out += [fp * np.ones_like(self.f) + 0j, fx * np.ones_like(self.f) + 0j]
            if RESP == "ce":
                out[2], out[3] = 0 * out[2], 0 * out[3]
            return tuple(out)
        if RESP == "ideal":
            one, zero = np.ones_like(self.f) + 0j, np.zeros_like(self.f) + 0j
            return one, zero, zero, one
        return lr.tdi_ae_response(self.f, *s)

    def fft(self, series):
        # x~(f) = sum x(t) exp(+2 pi i f t) (the convention of lisa_response.py): conj(fft(conj(x)))
        F = np.conj(np.fft.fft(np.conj(series * self.tap), LENGTH))
        return F[self.ip], F[self.im]


ANALYTIC = len(sys.argv) > 7 and sys.argv[7] == "analytic"   # test only: drop the -f content of every column


def column_ffts(g, c22, c32):
    a, b = g.fft(c22)
    c, d = g.fft(c32)
    if ANALYTIC:
        b, d = 0 * b, 0 * d
    return dict(p22=a, m22=b, p32=c, m32=d)


def hpx(colf, Y, amp):
    """h+~, hx~ on f > 0 for amplitude amp (complex scalar) times the column, at inclination coefficients Y."""
    y22, y32, y2m2, y3m2 = Y
    hp_f = amp * (y22 * colf["p22"] + y32 * colf["p32"]) + np.conj(amp * (y2m2 * colf["m22"] - y3m2 * colf["m32"]))
    chm_f = np.conj(amp * (y22 * colf["m22"] + y32 * colf["m32"])) + amp * (y2m2 * colf["p22"] - y3m2 * colf["p32"])
    return 0.5 * (hp_f + chm_f), 0.5j * (hp_f - chm_f)


def detector_vec(g, R, hp, hx):
    out = []
    for Rp, Rx in ((R[0], R[1]), (R[2], R[3])):
        d = (Rp * hp + Rx * hx) * g.wf
        out += [d.real, d.imag]
    return np.concatenate(out)


def real_cols(g, R, colf, Y):
    """Two real design columns (amp = 1, amp = i) of one complex column."""
    return [detector_vec(g, R, *hpx(colf, Y, a)) for a in (1.0, 1j)]


def analyse(g, R, Y, base, test, data, pred):
    """Fisher threshold along the prediction and the NR estimate of the tested complex coefficient."""
    cols = []
    for cf in base:
        cols += real_cols(g, R, cf, Y)
    cols += real_cols(g, R, test, Y)
    X = np.column_stack(cols)
    y = detector_vec(g, R, *hpx(data, Y, 1.0))
    sc = np.linalg.norm(X, axis=0)
    Q, Rr = np.linalg.qr(X / sc, mode="reduced")
    invR = np.linalg.solve(Rr, np.eye(Rr.shape[0])) / sc[:, None]
    beta = invR @ (Q.T @ y)
    cov = invR[-2:, :] @ invR[-2:, :].T
    est = complex(beta[-2], beta[-1])
    pv = np.array([pred.real, pred.imag])
    s_along = np.sqrt(pv @ cov @ pv) / abs(pred)
    dv = np.array([(est - pred).real, (est - pred).imag])
    s_dir = np.sqrt(dv @ cov @ dv) / max(np.linalg.norm(dv), 1e-300)
    return est / pred, s_along / abs(pred), s_dir / max(abs(est - pred), 1e-300), np.linalg.norm(y)


def main():
    t_start = time.time()
    rng = np.random.default_rng(20261203)
    sky = [(np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi)) for _ in range(NSKY)]
    g3 = Grid(3.0)
    data3 = column_ffts(g3, H22(g3.t + shift), H32(g3.t + shift))
    grids = {}
    for t0, N, n32 in CONF:
        if t0 not in grids:
            g = Grid(float(t0))
            grids[t0] = dict(g=g, data=column_ffts(g, H22(g.t + shift), H32(g.t + shift)), tones={}, drive={})
        G = grids[t0]
        g = G["g"]
        for n in range(8):
            if ("22", n) not in G["tones"]:
                u = exp_col(W[n], g.tau)
                G["tones"][("22", n)] = column_ffts(g, u, P22[n] * u)
        for k in range(len(M32)):
            if ("32", k) not in G["tones"]:
                w = exp_col(M32[k], g.tau)
                G["tones"][("32", k)] = column_ffts(g, P32[k] * w, w)
        one = np.ones_like(g.tau, dtype=complex)
        G["tones"][("dc", 22)] = column_ffts(g, one, 0 * one)
        G["tones"][("dc", 32)] = column_ffts(g, 0 * one, one)
        if "00c0" not in G["drive"]:
            G["drive"]["00c0"] = column_ffts(g, *joint_col(CH["00c0"], g.tau))
        if ("fam", N) not in G["drive"]:
            s22 = 0 * g.tau + 0j
            s32 = 0 * g.tau + 0j
            for q, c in CH.items():
                if c["nt"] <= N:
                    one_overtone, crosscheck = joint_col(c, g.tau)
                    s22 = s22 + transport(c, t0) * one_overtone
                    s32 = s32 + transport(c, t0) * crosscheck
            G["drive"][("fam", N)] = column_ffts(g, s22, s32)
    print(f"setup {time.time()-t_start:.1f} s; mass {MASS:.0e} Msun; f220 = {W[0].real/(2*np.pi*MASS*M_SUN_S)*1e3:.2f} mHz;"
          f" f* = {lr.F_STAR*1e3:.2f} mHz; nsky {NSKY}; pattern {PQ}")
    resp3 = [g3.response(s) for s in sky]
    rho_fo = np.sqrt(np.mean([np.linalg.norm(detector_vec(g3, R, *hpx(data3, ylm(0.0), 1.0))) ** 2 for R in resp3]))
    rows = []
    for inc in INCS:
        Y = ylm(np.radians(inc))
        rho = np.array([np.linalg.norm(detector_vec(g3, R, *hpx(data3, Y, 1.0))) for R in resp3])
        for t0, N, n32 in CONF:
            G = grids[t0]
            g = G["g"]
            base = [G["tones"][("22", n)] for n in range(N + 1)] + [G["tones"][("32", k)] for k in range(n32)] + \
                   [G["tones"][("dc", 22)], G["tones"][("dc", 32)]]
            for j, s in enumerate(sky):
                R = g.response(s)
                for test in ("00c0", "fam"):
                    col = G["drive"]["00c0"] if test == "00c0" else G["drive"][("fam", N)]
                    pred = transport(CH["00c0"], t0) if test == "00c0" else 1.0 + 0j
                    ratio, sig_rel, sig_dir_rel, _ = analyse(g, R, Y, base, col, G["data"], pred)
                    rows.append(dict(inc=inc, t0=t0, N=N, n32=n32, sky=j, test=test, rho=rho[j], rho_fo_ratio=rho[j] / rho_fo,
                                     est_re=ratio.real, est_im=ratio.imag, rho_star=rho[j] * sig_rel,
                                     rho_sys=rho[j] * sig_dir_rel))
        print(f" iota {inc:4.0f}: done ({time.time()-t_start:.0f} s); median rho/rho_fo,avg = {np.median(rho)/rho_fo:.3f}")
    tag = PQ + ("_direct" if DIRECT else "")
    out = Path(__file__).resolve().parents[1] / "data" / f"s2c_{RESP}_incl_M{MASS:.0e}_{tag}_n{NSKY}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # summary
    print("\nsummary (medians over sky/psi; 16-84% in brackets): rho*_actual, rho*_face-on-equiv = rho*/(rho/rho_fo,avg),"
          " NR estimate, rho_sys")
    for test in ("00c0", "fam"):
        for t0, N, n32 in CONF:
            print(f" [{test}] t0={t0} N={N} n32={n32}")
            for inc in INCS:
                sel = [r for r in rows if r["test"] == test and r["inc"] == inc and r["t0"] == t0 and r["N"] == N
                       and r["n32"] == n32]
                rs = np.array([r["rho_star"] for r in sel])
                fo = np.array([r["rho_star"] / r["rho_fo_ratio"] for r in sel])
                es = np.array([complex(r["est_re"], r["est_im"]) for r in sel])
                sy = np.array([r["rho_sys"] for r in sel])
                q = lambda a: np.percentile(a, [16, 50, 84])
                print(f"   iota {inc:3.0f}: rho* {q(rs)[1]:9.0f} [{q(rs)[0]:8.0f},{q(rs)[2]:8.0f}]  face-on-eq {q(fo)[1]:9.0f}"
                      f" [{q(fo)[0]:8.0f},{q(fo)[2]:8.0f}]  est {np.median(es.real):+.2f}{np.median(es.imag):+.2f}i"
                      f"  rho_sys {q(sy)[1]:9.0f}")
    print("written", out)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
