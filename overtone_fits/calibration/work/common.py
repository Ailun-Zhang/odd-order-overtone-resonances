'Shared machinery for calibration: z-parameterized drive, QNMs at chi*, detector weights, whitened FFT designs.'
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

WORK = Path(__file__).resolve().parent
TRACK = WORK.parent
ROOT = TRACK.parent                      # the release
LADDER_DATA = (_RELEASE_ROOT / 'spectrum/ladder') / "data"
CALIBRATION_DATA = (_RELEASE_ROOT / 'nr_product_test/acquisition') / "data"

CHI = 0.692085
MF = 0.9520                              # M_f / M_i used by the SM tables (frequency grid); CCE Lev6 gives 0.952017706
M_SUN_S = 4.9254909476412675e-6

# (2,2,n) QNMs at chi*, M_f omega (acquisition data/qnm_0305_injection.csv, continued fractions, n = 0..7)
W = np.array([0.5291226055429467 - 0.08108688553069812j,
              0.5174454192942782 - 0.2451717181422051j,
              0.4958140044637542 - 0.41396200354285534j,
              0.466932633117003 - 0.5869151998472734j,
              0.4359883002399234 - 0.7576566964008935j,
              0.4188100289447533 - 0.9236606933868384j,
              0.41854728138265895 - 1.1025451002977757j,
              0.4198916831820989 - 1.295411417431048j])
OMEGA_C = 2 * W[0] - np.conj(W[0])
DELTA = OMEGA_C - W[1]                   # SM: 0.01167719+0.00191106i
D = 1j * DELTA

# KY-frame calibration at +3 M_i (pair data/nr_parent_0305.csv row KY_Fig9_10; SM sec:obs)
A0 = 0.7856546891413169 - 0.11064703524431552j
B_SPLIT_KY = -1.3842595156253765 - 1.5466373336261354j
BD = -1.26418 - 1.53060j                 # dressed overtone (measured), held fixed when z changes
P = abs(A0) ** 2 * A0                    # parent product |A0|^2 A0
Z_KY = 0.233595 + 0.065330j              # KY Table I, I0^2 conj(I0) at chi*
R_RATIO = 1.83091 - 0.07571j             # z_ours/z_KY at chi = 0 (SM tab:channels)
DRIVE0_OURS = 0.00141385 - 0.00351766j   # -i Delta z_c at chi = 0 (ours), per unit parent product
Z_CASES = {"KY": Z_KY, "fixed": DRIVE0_OURS / (-1j * DELTA), "ratio": R_RATIO * Z_KY}


def drive_from_z(z):
    """Observables of the I0^2 conj(I0) channel at chi* for coupling z (KY normalization), B_d held fixed."""
    z = complex(z)
    C = z * P
    K = -D * C
    B = BD - C
    shift = 1j * K / BD                  # local dressed-pair shift of a freely fitted omega_221
    return dict(z=z, C=C, K=K, B=B, CB=C / B, shift=shift,
                dfreq=shift.real / W[1].real, dgamma=shift.imag / W[1].imag)


def exp_col(w, tau):
    return np.exp(-1j * w * tau)


def regular_col(tau, w=W[1], drive=OMEGA_C):
    d = 1j * (drive - w)
    return -exp_col(w, tau) * np.expm1(-d * tau) / d     # (u - v)/D, stable for small D


# ---------------------------------------------------------------- detector weights (from ladder detector.py)
def taper_window(t, end, width):
    if width == 0:
        return np.ones_like(t)
    margin = np.minimum.reduce([t, end - t, np.full_like(t, width)])
    return np.sin(np.pi * np.clip(margin, 0, None) / (2 * width)) ** 2


def lisa_weight(f):
    # Robson, Cornish & Liu (2019) Eqs. (1), (10), (11), (14), Table I: four-year Galactic confusion.
    result = np.zeros_like(f)
    keep = (f >= 1e-5) & (f <= .3)
    f = f[keep]
    length = 2.5e9
    transfer = 299792458 / (2 * np.pi * length)
    oms = (1.5e-11) ** 2 * (1 + (2e-3 / f) ** 4)
    acc = (3e-15) ** 2 * (1 + (4e-4 / f) ** 2) * (1 + (f / 8e-3) ** 4)
    instrument = 10 / (3 * length ** 2) * (oms + 4 * acc / (2 * np.pi * f) ** 4) * (1 + .6 * (f / transfer) ** 2)
    confusion = np.zeros_like(f)
    low_f = f < .02
    low = f[low_f]
    confusion[low_f] = (9e-45 * low ** (-7 / 3) * np.exp(-low ** .138 - 221 * low * np.sin(521 * low))
                        * (1 + np.tanh(1680 * (.00113 - low))))
    result[keep] = 1 / (instrument + confusion)
    return result


def lisa_psd(f):
    """One-sided sky-averaged LISA PSD S_n(f) [1/Hz] of Robson+19 with 4-yr confusion (inverse of lisa_weight)."""
    w = lisa_weight(np.atleast_1d(np.asarray(f, float)))
    out = np.full_like(w, np.inf)
    out[w > 0] = 1 / w[w > 0]
    return out


_CURVES = None


def _curves():
    global _CURVES
    if _CURVES is None:
        rows = list(csv.DictReader(open(LADDER_DATA / "response_design_asd.csv")))
        cur = {}
        for r in rows:
            cur.setdefault(r["design"], []).append((float(r["f_Hz"]), float(r["strain_ASD_per_sqrt_Hz"])))
        _CURVES = {k: dict(f=np.array([a for a, _ in v]), asd=np.array([b for _, b in v])) for k, v in cur.items()}
    return _CURVES


def interp_weight(f, curve, low, high):
    result = np.zeros_like(f)
    ok = (f >= low) & (f <= high) & (f >= curve["f"][0]) & (f <= curve["f"][-1])
    asd = np.exp(np.interp(np.log(f[ok]), np.log(curve["f"]), np.log(curve["asd"])))
    result[ok] = asd ** -2
    return result


def detector_weight(name, f):
    if name == "white":
        return np.ones_like(f)
    if name == "LISA":
        return lisa_weight(f)
    c = _curves()
    if name == "O5":
        return 2 * interp_weight(f, c["O5_LIGO"], 10, 4096) + interp_weight(f, c["O5_Virgo"], 10, 4096)
    if name == "ET-D":
        return interp_weight(f, c["ET_D"], 5, 4096)
    if name == "CE":
        return interp_weight(f, c["CE40"], 5, 4096)
    raise KeyError(name)


DEFAULT_MASS = {"white": 68.0, "O5": 68.0, "ET-D": 68.0, "CE": 68.0, "LISA": 1e6}


class Whitener:
    """Taper on [t0, tend] (M_i after peak), FFT, multiply by sqrt(weight): Euclidean norm = noise-weighted norm.

    With noise of unit variance per real component in these coordinates, the ringdown SNR of a waveform x is ||W(x)||
    and the Fisher covariance of complex linear amplitudes is (X^H X)^{-1} per quadrature (ladder convention).
    """

    def __init__(self, detector="LISA", mass=None, t0=3.0, tend=60.0, taper=1.0, step=0.025, length=262144,
                 mf=MF):
        mass = DEFAULT_MASS[detector] if mass is None else mass
        self.t0, self.tend, self.mf, self.step, self.length = t0, tend, mf, step, length
        self.t = t0 + np.arange(round((tend - t0) / step) + 1) * step
        self.tau = (self.t - t0) / mf
        self.tap = taper_window(self.t - t0, tend - t0, taper)
        freq_hats = np.fft.fftfreq(length, step / mf)          # in 1/M_f units
        f = np.abs(freq_hats) / (mass * M_SUN_S)
        weight = detector_weight(detector, f)
        self.active = weight > 0
        self.freq_hat = freq_hats[self.active]
        self.f_hz = f[self.active]
        self.sw = np.sqrt(weight[self.active] / weight.max()) / np.sqrt(length)

    def __call__(self, series):
        return np.fft.fft(series * self.tap, self.length)[self.active] * self.sw

    def tau_from(self, t_ref):
        return (self.t - t_ref) / self.mf


# ---------------------------------------------------------------- NR waveforms
def nr_r3():
    """(2,2) strain r h22/M_f of SXS:BBH:0305 as used for the SM Fisher tables (ladder data/response_nr22.csv)."""
    a = np.genfromtxt(LADDER_DATA / "response_nr22.csv", names=True, delimiter=",")
    return CubicSpline(a["t_after_peak_Minitial"], a["rh22_over_Mf_re"] + 1j * a["rh22_over_Mf_im"])


def nr_cce(variant="Lev6_R0267_SR"):
    """Superrest CCE h22 of SXS:BBH:0305 in the KY phase frame, peak-aligned, DC removed (acquisition analysis npz)."""
    z = np.load(CALIBRATION_DATA / f"analysis_0305_{variant}.npz")
    return CubicSpline(z["t_M"], z["h_ky"]), float(z["mf"])


def eight_tone_amplitudes(variant="Lev6_R0267_SR", t0=3, N=7, model="a"):
    """Linear-tone amplitudes A_n (n=0..N) of acquisition's free fit on [t0, 80M], referenced at t0, KY frame."""
    amps = {}
    with open(CALIBRATION_DATA / "fit_amplitudes_0305.csv") as f:
        for r in csv.DictReader(f):
            if (r["variant"] == variant and r["setting"] == "main" and float(r["t0_M"]) == t0
                    and int(r["N"]) == N and r["model"] == model):
                amps[int(r["n"])] = complex(float(r["amp_re"]), float(r["amp_im"]))
    return np.array([amps[n] for n in range(N + 1)])
