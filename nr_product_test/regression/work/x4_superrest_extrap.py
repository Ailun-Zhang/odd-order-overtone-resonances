'X4 superrest extrap.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"; os.environ["OMP_NUM_THREADS"] = "1"
import sys
from pathlib import Path
WORK = Path(__file__).resolve().parent; PF = WORK.parents[1]
os.environ["NUMBA_CACHE_DIR"] = str(WORK / "numba-cache")
sys.path.insert(0, str((_RELEASE_ROOT / 'nr_product_test/acquisition') / "work" / "acquisition")); sys.dont_write_bytecode = True
import decode  # noqa: E402,F401  (adds acquisition's pydeps)
import angular_quadrature as quadrature  # noqa: E402
sys.modules["spinsfast"] = quadrature
import numpy as np  # noqa: E402
import scri  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
LATE = (110.0, 145.0); cl = lambda l: np.sqrt((l - 1) * l * (l + 1) * (l + 2.0))


def transform(t, modes, alpha):
    w = scri.WaveformModes(t=t, data=modes[:, 4:], ell_min=2, ell_max=8, dataType=scri.h, frameType=scri.Inertial, m_is_scaled_out=True, r_is_scaled_out=True)
    g = w.to_grid(supertranslation=alpha, n_theta=49, n_phi=49)
    return np.asarray(g.t), quadrature.map2salm(g.data.reshape(-1, g.n_theta, g.n_phi), -2, 8)


def late(t, m):
    s = (t > LATE[0]) & (t < LATE[1]); return m[s].mean(axis=0)


for tag in sys.argv[1:]:
    z = np.load(WORK / "xdata" / f"{tag}.npz"); t = z["t"]; mf = float(z["mf"]); h = z["modes"] * mf
    a0 = np.zeros(81, complex); a0[6] = 1e-3
    t1, h1 = transform(t, h, a0); kap = (late(t1, h1)[6] - late(t, h)[6]) / 1e-3 / cl(2)          # d h_l0(late) / d alpha_l0 = kap * c_l
    alpha = np.zeros(81, complex)
    for it in range(2):
        tc, hc = (t, h) if it == 0 else transform(t, h, alpha); off = late(tc, hc)
        for l in range(2, 9):
            for m in range(-l, l + 1):
                alpha[l * (l + 1) + m] -= off[l * (l + 1) + m] / (kap * cl(l))
        for l in range(2, 9):                                                               # reality of alpha
            for m in range(1, l + 1):
                v = 0.5 * (alpha[l * (l + 1) + m] + (-1) ** m * np.conj(alpha[l * (l + 1) - m])); alpha[l * (l + 1) + m] = v; alpha[l * (l + 1) - m] = (-1) ** m * np.conj(v)
            alpha[l * (l + 1)] = alpha[l * (l + 1)].real
    tn, hn = transform(t, h, alpha); h22 = hn[:, 8]; j = int(np.argmax(abs(h22))); win = slice(j - 4, j + 5); sp = CubicSpline(tn[win], h22[win])
    tp = tn[j] + minimize_scalar(lambda x: -abs(sp(tn[j] + x)) ** 2, bounds=(tn[j - 1] - tn[j], tn[j + 1] - tn[j]), method="bounded").x
    grid = np.arange(-30.0, tn[-1] - tp - 0.5, 0.1); out = CubicSpline(tn - tp, hn, axis=0)(grid) / mf
    np.savez_compressed(WORK / "xdata" / f"{tag}_SR.npz", t=grid, modes=out, mf=mf, chi=float(z["chi"]), alpha_re=alpha.real, alpha_im=alpha.imag)
    lo = late(grid, out); s = (grid > 110) & (grid < 145)
    print(f"{tag}_SR: kappa {kap.real:+.3f}{kap.imag:+.3f}i; alpha_20 {alpha[6].real:+.5f}, alpha_40 {alpha[20].real:+.2e}, max |alpha_(l,m!=0)| {max(abs(alpha[l*(l+1)+m]) for l in range(2,9) for m in range(1,l+1)):.1e};"
          f" peak shift {tp:+.3f} M; late means after: h20 {lo[6].real:+.1e}, h22 {abs(lo[8]):.1e}, h44 {abs(lo[24]):.1e}; late rms |h22| {np.sqrt(np.mean(abs(out[s, 8])**2)):.1e}, |h66| {np.sqrt(np.mean(abs(out[s, 48])**2)):.1e}")
