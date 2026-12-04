'Sourced radial Teukolsky solve on a complex contour (KY/helicity-style arcs), M = 1.'
import numpy as np
import modes as M


def cheb_gauss(N):
    j = np.arange(N)
    x = np.cos((2 * j + 1) * np.pi / (2 * N))[::-1]          # increasing
    wb = ((-1.0) ** j * np.sin((2 * j + 1) * np.pi / (2 * N)))[::-1]
    D = np.zeros((N, N))
    for i in range(N):
        for k in range(N):
            if i != k:
                D[i, k] = (wb[k] / wb[i]) / (x[i] - x[k])
        D[i, i] = -np.sum(D[i, :])
    return x, wb, D


def bary_eval(x, wb, fvals, x0):
    d = x0 - x
    if np.any(d == 0):
        return fvals[np.argmin(np.abs(d))]
    q = wb / d
    return np.sum(q * fvals) / np.sum(q)


class Path:
    def __init__(self, chi, beta_deg, N):
        self.chi = chi
        b = np.sqrt(1 - chi * chi)
        self.rp, self.rm = 1 + b, 1 - b
        self.beta = np.radians(beta_deg)
        x, wb, D = cheb_gauss(N)
        self.x, self.wb, self.Dx = x, wb, D
        t = (x + 1) / 2
        self.t = t
        be = self.beta
        R = (1 / self.rp) * (1 - t) * np.exp(1j * be * t)
        Rt = (1 / self.rp) * (-1 + (1 - t) * 1j * be) * np.exp(1j * be * t)
        Rtt = (1 / self.rp) * (-2j * be + (1 - t) * (1j * be) ** 2) * np.exp(1j * be * t)
        self.R, self.r = R, 1 / R
        rp, rm = self.rp, self.rm
        u = (1 - rp * R) / (1 - rm * R)
        du_dR = (-rp * (1 - rm * R) + rm * (1 - rp * R)) / (1 - rm * R) ** 2      # = -(rp-rm)/(1-rm R)^2
        d2u_dR2 = -2 * (rp - rm) * rm / (1 - rm * R) ** 3
        self.u = u
        self.ut = du_dR * Rt
        self.utt = d2u_dR2 * Rt * Rt + du_dR * Rtt
        self.Dt = 2 * D                     # d/dt

    def operator(self, cs):
        c0, c1, c2, c3, c4 = cs
        u, ut, utt, Dt = self.u, self.ut, self.utt, self.Dt
        Du = np.diag(1 / ut) @ Dt
        Duu = np.diag(1 / ut ** 2) @ (Dt @ Dt - np.diag(utt / ut) @ Dt)
        return np.diag(u * (1 - u) ** 2) @ Duu + np.diag(c0 + c1 * u + c2 * u * u) @ Du + np.diag(c3 + c4 * u)

    def solve(self, cs, g):
        A = self.operator(cs)
        f = np.linalg.solve(A, g)
        return f, bary_eval(self.x, self.wb, f, 1.0), bary_eval(self.x, self.wb, f, -1.0)

    def Phi_and_lnP(self, W, s, m):
        """Phi = Delta u_r^2/(u(1-u)^2) and log[exp(i W h)/P] with h = r + 2 log r (for factored sources)."""
        chi = self.chi
        r = self.r
        Delta = r * r - 2 * r + chi * chi
        rp, rm = self.rp, self.rm
        u = self.u
        ur = (rp - rm) / (r - rm) ** 2
        Phi = Delta * ur * ur / (u * (1 - u) ** 2)
        wL, aL = 2 * W, chi / 2
        b = np.sqrt(1 - chi * chi)
        sigp = (wL * (rp / 2) - aL * m) / b
        rL = r / 2
        lnP = 1j * wL * rL + (-1 - s + 1j * wL + 1j * sigp) * np.log(rL - rm / 2) + (-s - 1j * sigp) * np.log(rL - rp / 2)
        lnEh = 1j * W * (r + 2 * np.log(r))
        return Phi, lnEh - lnP
