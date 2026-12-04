'dilation S4: daughter projection of the exchange with a pure time-dependent RESCALING of Kerr, H = exp(-q tau) g_eps,\nintegrated from a fixed throat radius x0 to a fixed exterior radius r1 = 1 + z1 on smooth finite-spin Kerr.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import sys
import time
import csv
from pathlib import Path

import numpy as np
from scipy import special

HERE = Path(__file__).resolve().parent
PF = HERE.parents[1]
MATCHING_DIR = (_RELEASE_ROOT / 'near_horizon/matching') / "work"
sys.path.insert(0, str(MATCHING_DIR))
from axial_constraint import PROJECTION_DIR, ETA, P, hertz, radial, smooth, data, einstein  # noqa: E402
from gauge_interface import Shell, surface_current  # noqa: E402
from gravity_controls import calibrate, K2  # noqa: E402
from fields import matrix  # noqa: E402

LAMJ = -22.935435492833


class Rescale:
    def __init__(self, e, cal, profile="const"):
        self.e = e
        self.profile = profile
        a, kap = np.sqrt(1 - e * e), e / (2 * (1 + e))
        hs = [smooth(e, n, 22, 12, -P.imag, ETA)[0] for n in (0, 1)]
        ws = [a / (1 + e) - 1j * kap * s for s in hs]
        self.shell = Shell(e, ws, 42)
        self.shell.dual_mix = cal
        self.q = 2 * self.shell.primed[0].real
        self.be = e * self.shell.d

    def sample(self, l):
        """l = log z, z = r - 1 = eps d x.  Returns (density, remainder, flux) with the p/k2 factor; density and
        remainder are per d(log z)."""
        x = np.exp(l) / self.be
        z, gb, bg, h, left, wt = self.shell.modes(x)
        q = self.q
        if self.profile == "const":
            val, dx, ddx = 1.0, 0.0, 0.0
        elif self.profile == "ret":             # retarded rescaling: alpha = exp(-2 gamma_0 u) = exp(-q tau) exp(2 q kappa' r*)
            e = self.e
            r = 1 + self.be * x
            a2 = 1 - e * e
            rp, rm = 1 + e, 1 - e
            Dk = (r - rp) * (r - rm)
            kp = e / (2 * (1 + e)) * self.shell.d
            rs = r + 2 * np.log(r - rm) + (rp / e) * np.log((r - rp) / (r - rm))
            rs0 = 2 + 2 * np.log(2 - rm) + (rp / e) * np.log((2 - rp) / (2 - rm))      # normalize alpha = exp(-q tau) at r = 2
            d1 = self.be * (r * r + a2) / Dk                                         # d r*/dx
            d2 = self.be ** 2 * (2 * r * Dk - (r * r + a2) * (2 * r - 2)) / Dk ** 2  # d^2 r*/dx^2
            c = 2 * q * kp
            val = np.exp(c * (rs - rs0))
            dx = val * c * d1
            ddx = val * ((c * d1) ** 2 + c * d2)
        else:                                   # w = 1/r, r = 1 + eps d x  (control: conformal factor not constant)
            r = 1 + self.be * x
            val, dx, ddx = 1 / r, -self.be / r ** 2, 2 * self.be ** 2 / r ** 3
        alpha = val + (z - x) * dx + (z - x) ** 2 * (ddx / 2)
        H = data(matrix(lambda i, j: alpha * gb[i][j]), -q, 0, len(wt))
        direct = -einstein(bg, h, H)[3]
        gi = np.linalg.inv(bg[0])
        bup = gi @ left[0] @ gi

        def project(t):
            return wt @ np.einsum("nij,nij->n", bup, t)

        # -G_2(h, alpha g) = E(alpha h) - D_g[-nabla nabla alpha + g Box alpha][h], alpha = exp(-q tau)
        grad = np.array([-q * val, dx, 0, 0], dtype=complex)
        dd = np.zeros((4, 4), dtype=complex)
        dd[0, :] = dd[:, 0] = -q * grad
        dd[1, 1] = ddx

        def lower(d):
            return (d.swapaxes(1, 2) + d.transpose(0, 2, 3, 1) - d) / 2
        conn = np.einsum("nrm,nmij->nrij", gi, lower(bg[1]))
        dc = np.einsum("nrm,nmij->nrij", gi, lower(h[1]) - np.einsum("nab,nbij->naij", h[0], conn))
        cov = dd - np.einsum("nkij,k->nij", conn, grad)
        dconn = np.einsum("nkij,k->nij", dc, grad)
        trace = lambda u, v: np.einsum("nij,nij->n", u, v)  # noqa: E731
        box = trace(gi, cov)
        dbox = -trace(gi @ h[0] @ gi, cov) - trace(gi, dconn)
        remainder = -(dconn + h[0] * box[:, None, None] + bg[0] * dbox[:, None, None])
        part = (val * h[0], val * h[1] + grad[None, :, None, None] * h[0][:, None])
        dt = self.shell.primed[1] - self.shell.primed[0] - q
        flux = surface_current(bg, part, left, wt, 1)
        tim = dt * surface_current(bg, part, left, wt, 0)
        fac = P / K2
        return fac * np.array([x * project(direct), x * (project(remainder) + tim), flux])


def integrate(obj, x0, z1, order=14, width=0.35):
    l0, l1 = np.log(obj.be * x0), np.log(z1)
    nseg = max(1, int(np.ceil((l1 - l0) / width)))
    edges = np.linspace(l0, l1, nseg + 1)
    u, wt = special.roots_legendre(order)
    vol = rem = 0j
    for a, b in zip(edges[:-1], edges[1:]):
        vals = np.array([obj.sample(a + (1 + y) * (b - a) / 2) for y in u])
        vol += (b - a) / 2 * (wt @ vals[:, 0])
        rem += (b - a) / 2 * (wt @ vals[:, 1])
    f0, f1 = obj.sample(l0)[2], obj.sample(l1)[2]
    return vol, rem, f1 - f0, f0, f1, nseg


def main():
    x0 = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
    z1 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    profile = "const"
    args = sys.argv[3:]
    if args and args[0] in ("const", "invr", "ret"):
        profile, args = args[0], args[1:]
    eps_list = [float(v) for v in args] or [1e-2, 2.5e-3, 6.25e-4, 1.5625e-4]
    with np.load(PROJECTION_DIR / "gravity_primary_metrics.npz") as f:
        cal, _, _ = calibrate(dict(f), 17, 44, 6)
    original = hertz.radial
    hertz.radial = radial
    tag = "x0_%g_z1_%g%s" % (x0, z1, "" if profile == "const" else "_" + profile)
    rows = []
    try:
        for e in eps_list:
            t0 = time.time()
            obj = Rescale(e, cal, profile)
            vol, rem, dflux, f0, f1, nseg = integrate(obj, x0, z1)
            err = abs(vol - rem - dflux)
            rows.append((e, x0, z1, nseg, vol, rem, dflux, f0, f1, err))
            print("eps %.6g x0 %g z1 %g segs %d | I = %.10f%+.10fi | rem %.8f%+.8fi | flux(z1) %.3e%+.3ei  flux(x0) %.8f%+.8fi"
                  " | identity error %.2e | %.0f s" % (e, x0, z1, nseg, vol.real, vol.imag, rem.real, rem.imag, f1.real,
                                                       f1.imag, f0.real, f0.imag, err, time.time() - t0), flush=True)
            obj.shell.modes.cache_clear()
    finally:
        hertz.radial = original
    with (HERE / ("rescale_projection_%s.csv" % tag)).open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow("eps x0 z1 segments I remainder flux_difference flux_x0 flux_z1 identity_error".split())
        out.writerows(rows)
    print("differences between successive eps (if I = I_0 + eps c: |dI|/d(eps) = const):")
    for (e1, *_r1), (e2, *_r2) in zip(rows[:-1], rows[1:]):
        d = _r1[3] - _r2[3]
        print("  eps %.6g -> %.6g : dI = %.3e%+.3ei, |dI|/(eps1-eps2) = %.5f, (-lambda_J)|dI|/(eps1-eps2) = %.4f" % (
            e1, e2, d.real, d.imag, abs(d) / (e1 - e2), -LAMJ * abs(d) / (e1 - e2)))


if __name__ == "__main__":
    main()
