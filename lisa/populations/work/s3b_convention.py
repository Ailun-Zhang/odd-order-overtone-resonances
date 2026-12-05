'S3b convention.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
MASS = sys.argv[1] if len(sys.argv) > 1 else "1e6"
sys.argv = ["s2c", MASS, "1", "ky", "3:5:4", "0", "lisa"]
import numpy as np  # noqa: E402
import s2c_lisa_inclination as S  # noqa: E402
import lisa_response as lr  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
H22, H32, shift = S.H22, S.H32, S.shift
W, MF = S.W, S.MF
# --- time of the 22-mode luminosity peak (|dh/dt| max) relative to the strain peak
tt = np.arange(-30, 40, 0.005)
h = H22(tt + shift)
dh = H22.derivative()(tt + shift)
t_amp = tt[np.argmax(abs(h))]
t_lum = tt[np.argmax(abs(dh))]
print(f"peak |h22| at {t_amp:+.3f} M_i, peak |dh22/dt| (luminosity) at {t_lum:+.3f} M_i after the strain peak")
# --- amplitude normalization of the CCE strain: compare late-time |h22| with the fitted A0 (r h/M_f units at +3 M_i)
A0 = S.CH["00c0"]["P"]  # placeholder to keep namespace; real A0 below
from common import A0 as A0_KY  # noqa: E402
for tl in (25.0, 30.0, 40.0):
    model = abs(A0_KY) * np.exp(W[0].imag * (tl - 3) / MF)
    print(f"  |h22(t={tl})| = {abs(H22(tl + shift)):.5f}; |A0(t)| (KY fit, M_f units) = {model:.5f}; ratio {abs(H22(tl+shift))/model:.4f}")
eta = 1.22 / (1 + 1.22) ** 2
A22 = 0.864 * eta
print(f"eta = {eta:.4f}, A22 = 0.864 eta = {A22:.4f} (units of M/r)")

g = S.Grid(3.0)
rng = np.random.default_rng(7)
sky = [(np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi), rng.uniform(0, np.pi)) for _ in range(200)]
resp = [lr.tdi_ae_response(g.f, *s) for s in sky]
Y0 = S.ylm(0.0)


def rms_snr(colf):
    return np.sqrt(np.mean([np.linalg.norm(S.detector_vec(g, R, *S.hpx(colf, Y0, 1.0))) ** 2 for R in resp]))


def ffts_from(series):
    F = np.conj(np.fft.fft(np.conj(series), S.LENGTH))
    return F[g.ip], F[g.im]


data = S.column_ffts(g, H22(g.t + shift), H32(g.t + shift))
rho_ours = rms_snr(data)
# pure 220 from +3 M_i with the fitted A0 (no overtones), same window and tapers
u0 = abs(A0_KY) * S.exp_col(W[0], g.tau)
rho_220_3 = rms_snr(S.column_ffts(g, u0, S.P22[0] * u0))


def fh_snr(amp_mf_units, t_start):
    """Flanagan-Hughes SNR of a pure 220 with |h22| = amp (r h/M_f units) at t_start, symmetric envelope, rho^2/2."""
    ts = t_start + (np.arange(int(120 / S.STEP)) * S.STEP - 60.0)
    taus = (ts - t_start) / MF
    s22 = amp_mf_units * np.exp(-1j * W[0].real * taus) * np.exp(W[0].imag * abs(taus))
    a, b = ffts_from(s22)
    c, d = ffts_from(S.P22[0] * s22)
    return rms_snr(dict(p22=a, m22=b, p32=c, m32=d)) / np.sqrt(2)


print(f"\nM_f,z = {float(MASS):.0e} Msun: rho_ours(full NR, 3-60 M_i) = {rho_ours:.5e} (arbitrary distance units)")
print(f"  pure 220 from +3 M_i (fitted |A0|, same window): {rho_220_3:.5e} -> full/220 = {rho_ours/rho_220_3:.3f}")
rows = []
for label, amp in (("M = M_f", A22), ("M = M_i (A22/0.952 in M_f units)", A22 / 0.952)):
    for tstart in (t_lum + 10.0, t_lum + 10.0 / 0.952):
        rb = fh_snr(amp, tstart)
        rows.append((label, tstart, rb, rho_ours / rb))
        print(f"  Bhagwat convention [{label}, start {tstart:.2f} M_i]: rho_B = {rb:.5e} -> c = rho_ours/rho_B = {rho_ours/rb:.3f}")
# the NR 220 amplitude at the Bhagwat start, for comparison with 0.864 eta
for tstart in (t_lum + 10.0,):
    a_nr = abs(A0_KY) * np.exp(W[0].imag * (tstart - 3) / MF)
    print(f"  fitted |A0| at the Bhagwat start ({tstart:.2f} M_i): {a_nr:.4f} (M_f units) vs A22 = {A22:.4f} -> NR/fit-formula "
          f"amplitude ratio {a_nr/A22:.3f}; FH SNR with the NR amplitude: c = {rho_ours/fh_snr(a_nr, tstart):.3f}")
