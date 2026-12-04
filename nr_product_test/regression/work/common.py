'Common.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["OMP_NUM_THREADS"] = "1"; os.environ["MKL_NUM_THREADS"] = "1"
import sys
from pathlib import Path
import numpy as np

WORK = Path(__file__).resolve().parent
PF = WORK.parents[1]
sys.path.insert(0, str(WORK))
from qnm_leaver import qnm_table  # noqa: E402

FRAME_DIR = (_RELEASE_ROOT / 'overtone_fits/calibration') / "work" / "data"
# name: (binary, primary file, [variant files: lower resolution, second worldtube radius], harmonic_content/calibration start window)
SIMS = {
    "0001": ("q=1, nonspinning", "s7_0001_Lev5_R0292.npz", ["s7_0001_Lev4_R0292.npz", "s7_0001_Lev5_R0513.npz"], (10, 16)),
    "0005": ("q=1, +0.2/-0.2", "s7_0005_Lev5_R0274.npz", ["s7_0005_Lev4_R0274.npz", "s7_0005_Lev5_R0482.npz"], (10, 16)),
    "0006": ("q=1, +0.4/-0.4", "s7_0006_Lev5_R0273.npz", ["s7_0006_Lev4_R0273.npz", "s7_0006_Lev5_R0479.npz"], (10, 16)),
    "0007": ("q=1, +0.6/-0.6", "s7_0007_Lev5_R0270.npz", ["s7_0007_Lev4_R0270.npz", "s7_0007_Lev5_R0472.npz"], (10, 16)),
    "0305": ("q=1.22, 0.33/-0.44", "0305_Lev6_R0267_SR_allmodes.npz", ["0305_Lev5_R0267_SR_allmodes.npz", "0305_Lev6_R0433_SR_allmodes.npz"], (8, 14)),
    "0002": ("q=1, +0.2/+0.2", "s7_0002_Lev5_R0261.npz", ["s7_0002_Lev4_R0261.npz", "s7_0002_Lev5_R0458.npz"], (10, 16)),
    "0003": ("q=1, +0.4/+0.4", "s7_0003_Lev5_R0250.npz", ["s7_0003_Lev4_R0250.npz", "s7_0003_Lev5_R0438.npz"], (12, 18)),
    "0004": ("q=1, +0.6/+0.6", "s7_0004_Lev5_R0236.npz", ["s7_0004_Lev4_R0236.npz", "s7_0004_Lev5_R0410.npz"], (14, 20)),
}
ORDER = ["0001", "0005", "0006", "0007", "0305", "0002", "0003", "0004"]

# Table S30. Z66_000 multiplies the cube of the spherical (2,2) strain.
Z66_000 = {0.0: 0.0403443356 - 0.0065340106j, 0.4716: 0.0372919 - 0.0032857j, 0.6864: 0.0336179 - 0.0019736j,
           0.692085: 0.0334905 - 0.0019453j,
           0.7464: 0.0321721 - 0.0017011j, 0.8038: 0.0305430 - 0.0015061j, 0.8578: 0.0287138 - 0.0014009j}
Z76_000 = {0.4716: 0.0029293 - 0.0007203j, 0.692085: 0.0045880 - 0.0008507j, 0.7464: 0.0050257 - 0.0008525j,
           0.8038: 0.0055026 - 0.0008393j, 0.8578: 0.0059676 - 0.0008110j}
Z66_001 = {0.0: 0.112067 - 0.025846j, 0.692085: 0.097309 - 0.004794j}
# The reflection-symmetric R44_00 combines UU and 2 UB. Table S33 gives R44_01 and R44_11.
R44_00_R38 = {0.692085: (0.1233731591 - 0.0012221699j) + 2 * (0.0081194652 - 0.0007560011j),
              0.7464: (0.1207059077 - 0.0005254386j) + 2 * (0.0081120038 - 0.0009239319j),
              0.8038: (0.1173300616 + 0.0001136476j) + 2 * (0.0081157973 - 0.0011185297j),
              0.8578: (0.1134228912 + 0.0005659204j) + 2 * (0.0081374652 - 0.0013146753j)}

_poly = lambda c, x: sum(ci * x ** i for i, ci in enumerate(c))


def r44_kmy(chi):
    """Khera-Ma-Yang polynomial fits (as in harmonic_content's scripts): R++ + R+-."""
    return (_poly([0.137, -0.00485, 0.0167, -0.2604, 0.8975, -1.617, 1.434, -0.5063], chi) * np.exp(1j * _poly([-0.08375, 0.09052, 0.1573, -0.947, 3.078, -5.277, 4.554, -1.574], chi))
            + _poly([0.01651, 0.0004883, -9.269e-05, -0.02175, 0.08652, -0.1513, 0.1265, -0.04002], chi) * np.exp(1j * _poly([0.05858, -0.1377, -0.1421, 1.362, -6.616, 13.41, -12.76, 4.635], chi)))


def interp_chi(table, chi):
    """Polynomial interpolation in chi through the tabulated spins (real and imaginary parts), nearest 4 points."""
    xs = np.array(sorted(table)); ys = np.array([table[x] for x in xs])
    idx = np.argsort(abs(xs - chi))[:min(4, len(xs))]
    p = np.polyfit(xs[idx], ys[idx].real, len(idx) - 1); q = np.polyfit(xs[idx], ys[idx].imag, len(idx) - 1)
    return complex(np.polyval(p, chi), np.polyval(q, chi))


def z66_theory(chi):
    for c, v in Z66_000.items():
        if abs(c - chi) < 2e-4:
            return v
    return interp_chi(Z66_000, chi)


KEYS = ([(2, 2, n) for n in range(8)] + [(3, 2, n) for n in range(4)] + [(4, 2, 0), (2, -2, 0), (2, -2, 1), (3, -2, 0)]
        + [(4, 4, n) for n in range(7)] + [(5, 4, n) for n in range(3)] + [(6, 4, 0), (4, -4, 0)]
        + [(6, 6, n) for n in range(8)] + [(7, 6, n) for n in range(4)] + [(8, 6, n) for n in range(2)] + [(6, -6, 0)]
        + [(3, 3, n) for n in range(4)] + [(4, 3, 0)] + [(5, 5, n) for n in range(4)] + [(6, 5, 0), (6, 5, 1)]
        + [(8, 8, n) for n in range(4)] + [(9, 8, 0)])


class Sim:
    def __init__(self, name, variant=None, path=None):
        self.name = name
        binary, prim, var, win = SIMS[name]
        f = path or (FRAME_DIR / (prim if variant is None else var[variant]))
        z = np.load(f)
        self.file = Path(f).name; self.binary = binary; self.window = win
        self.t = z["t"]; self.mf = float(z["mf"]); self.chi = float(z["chi"]); self.tau = self.t / self.mf
        self.modes = z["modes"]
        self.W = qnm_table(round(self.chi, 6), KEYS)
        self.one = np.ones_like(self.tau, dtype=complex)
        self.odd = abs(self.h(3, 3)[np.argmin(abs(self.t))]) > 1e-4

    def h(self, l, m):
        return self.modes[:, l * (l + 1) + m]

    def e(self, key):
        """exp(-i w tau) for a QNM key (l, m, n) or a complex frequency."""
        w = self.W[key] if isinstance(key, tuple) else key
        return np.exp(-1j * w * self.tau)

    def mask(self, t0, T=70.0):
        return (self.t >= t0) & (self.t <= T)


def lsq(y, msk, cols, return_resid=False):
    X = np.column_stack(cols)[msk]; s = np.linalg.norm(X, axis=0)
    c, *_ = np.linalg.lstsq(X / s, y[msk], rcond=None)
    r = y[msk] - (X / s) @ c
    if return_resid:
        return c / s, np.sqrt(np.mean(abs(r) ** 2)), r
    return c / s, np.sqrt(np.mean(abs(r) ** 2))


fmt = lambda x: f"{abs(x):.4f}@{np.degrees(np.angle(x)):+5.1f}"
fmt5 = lambda x: f"{abs(x):.5f}@{np.degrees(np.angle(x)):+6.2f}"
RHO33 = (1.65 - 0.241j) / (1.85 - 0.134j)
