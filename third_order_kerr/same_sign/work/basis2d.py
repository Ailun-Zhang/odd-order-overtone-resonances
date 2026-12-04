'2D spectral basis for h.n=0 second-order metrics on a complex radial contour (scoping Path: R = 1/r = (1/r+)(1-t)e^{i beta t}).'
import numpy as np
import jets as J
import modes as M

SPIN = [0, 1, -1, 2, -2, 0]
PH = [2, 1, 1, 0, 0, 0]


class Basis:
    def __init__(self, chi, beta_deg, W, m, Nt, Nth, q=(2, 2, 2, 2, 2, 2), spin=None, ph=None):
        self.chi, self.W, self.m, self.Nt, self.Nth = chi, W, m, Nt, Nth
        b = np.sqrt(1 - chi * chi)
        self.rp, self.rm = 1 + b, 1 - b
        self.beta = np.radians(beta_deg)
        self.sig = (2 * self.rp * W - chi * m) / (self.rp - self.rm)
        self.spin = list(SPIN if spin is None else spin)
        self.ph = list(PH if ph is None else ph)
        self.nc = len(self.spin)
        self.q = list(q) if len(q) == self.nc else [q[0]] * self.nc
        self.js = [list(range(max(abs(s), abs(m)), max(abs(s), abs(m)) + Nth)) for s in self.spin]

    # contour map and its inverse
    def R_of_t(self, t):
        return (1 / self.rp) * (1 - t) * np.exp(1j * self.beta * t)

    def r_of_t(self, t):
        return 1 / self.R_of_t(t)

    def t_of_r(self, r0):
        R0 = 1 / r0
        t = 0.5
        for _ in range(60):
            F = self.R_of_t(t) - R0
            Fp = (1 / self.rp) * (-1 + (1 - t) * 1j * self.beta) * np.exp(1j * self.beta * t)
            dt = F / Fp
            t = t - dt
            if abs(dt) < 1e-15:
                break
        return t

    def t_jet(self, rjet):
        t0 = self.t_of_r(rjet.val)
        R = 1 / rjet
        t = J.Jet.const(t0, rjet.N)
        for _ in range(rjet.N + 2):
            e = J.exp(t * (1j * self.beta))
            F = (1 / self.rp) * (1 - t) * e - R
            Fp = (1 / self.rp) * (-1 + (1 - t) * (1j * self.beta)) * e
            t = t - F / Fp
        return t

    def radial_jets(self, k, rjet):
        """List of Nt jets P_k(r) T_i(2t-1) (jets in r only)."""
        W = self.W
        p, q, sig = self.ph[k], self.q[k], self.sig
        P = J.exp((-p - 1j * sig) * J.log(rjet - self.rp) + (p + 1j * sig + q + 2j * W) * J.log(rjet - self.rm)
                  - 2j * W * J.log(rjet))
        x = self.t_jet(rjet) * 2 - 1
        out = [P, P * x]
        Tm, T = J.Jet.const(1.0, rjet.N), x
        for i in range(2, self.Nt):
            Tm, T = T, x * T * 2 - Tm
            out.append(P * T)
        return out[: self.Nt]

    def angular_jets(self, k, thjet):
        s = self.spin[k]
        return [M.swsh_jet(s, j, self.m, thjet) for j in self.js[k]]


def univariate_coeffs(jets_list, which):
    """Extract 1D Taylor coefficients (array [n_func, N+1]) from jets that depend on one variable only."""
    if which == 0:
        return np.array([jt.c[:, 0] for jt in jets_list])
    return np.array([jt.c[0, :] for jt in jets_list])
