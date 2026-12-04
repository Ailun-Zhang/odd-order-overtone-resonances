'Analytic lip difference of the m=0 second-order field: Delta h2 = h2(+88 lip) - h2(-88 lip) is a horizon-regular VACUUM\nperturbation, built as ORG/CCK metrics from horizon-regular Hertz potentials (s=+2 radial solutions at (W, m=0)).'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
from scipy.integrate import solve_ivp
import jets as J
import modes as M


class RadialIn:
    def __init__(self, chi, W, s, m, A, beta_deg, nterms=400):
        self.chi, self.W, self.s, self.m, self.A = chi, W, s, m, A
        self.cs = M.leaver_c(W, chi, s, m, A)
        self.an = M.leaver_forward(W, chi, s, m, A, nterms)
        b = np.sqrt(1 - chi * chi)
        self.rp, self.rm = 1 + b, 1 - b
        self.beta = np.radians(beta_deg)

    # contour
    def u_of_t(self, t):
        R = (1 / self.rp) * (1 - t) * np.exp(1j * self.beta * t)
        return (1 - self.rp * R) / (1 - self.rm * R)

    def du_dt(self, t):
        R = (1 / self.rp) * (1 - t) * np.exp(1j * self.beta * t)
        Rt = (1 / self.rp) * (-1 + (1 - t) * 1j * self.beta) * np.exp(1j * self.beta * t)
        dudR = -(self.rp - self.rm) / (1 - self.rm * R) ** 2
        return dudR * Rt

    def series(self, u):
        n = np.arange(len(self.an))
        f = np.sum(self.an * u ** n)
        fp = np.sum(self.an[1:] * n[1:] * u ** (n[1:] - 1))
        return f, fp

    def rhs(self, t, y):
        c0, c1, c2, c3, c4 = self.cs
        u = self.u_of_t(t)
        f, fp = y[0] + 1j * y[1], y[2] + 1j * y[3]
        fpp = -((c0 + c1 * u + c2 * u * u) * fp + (c3 + c4 * u) * f) / (u * (1 - u) ** 2)
        ut = self.du_dt(t)
        d = [fp * ut, fpp * ut]
        return [d[0].real, d[0].imag, d[1].real, d[1].imag]

    def integrate(self, t_nodes, u_start=0.3):
        """f and f' (d/du) at the requested t (sorted), integrating outward from |u| = u_start."""
        tt = np.linspace(0, 0.9, 9001)
        ts = tt[np.argmin(np.abs(np.abs(self.u_of_t(tt)) - u_start))]
        f0, fp0 = self.series(self.u_of_t(ts))
        out = np.zeros((len(t_nodes), 2), complex)
        inner = t_nodes <= ts
        for k in np.where(inner)[0]:
            out[k] = self.series(self.u_of_t(t_nodes[k]))
        outer = np.where(~inner)[0]
        if len(outer):
            sol = solve_ivp(self.rhs, (ts, t_nodes[outer].max()), [f0.real, f0.imag, fp0.real, fp0.imag],
                            method="DOP853", rtol=1e-12, atol=1e-14, t_eval=t_nodes[outer], dense_output=False)
            assert sol.success, sol.message
            out[outer, 0] = sol.y[0] + 1j * sol.y[1]
            out[outer, 1] = sol.y[2] + 1j * sol.y[3]
        self.ts = ts
        return out

    def taylor_u(self, u0, f0, fp0, K):
        """Taylor coefficients b_k (k<=K) of f around u0 from the ODE p2 f'' + p1 f' + p0 f = 0."""
        c0, c1, c2, c3, c4 = self.cs
        # p2 = u(1-u)^2 = u - 2u^2 + u^3 ; p1 = c0 + c1 u + c2 u^2 ; p0 = c3 + c4 u   (expanded around u0: u = u0 + d)
        def shift(coefs):
            # coefficients in powers of d of sum coefs[k] u^k
            out = np.zeros(len(coefs), complex)
            from math import comb
            for k, ck in enumerate(coefs):
                for j in range(k + 1):
                    out[j] += ck * comb(k, j) * u0 ** (k - j)
            return out
        p2 = shift(np.array([0, 1, -2, 1], complex))
        p1 = shift(np.array([c0, c1, c2], complex))
        p0 = shift(np.array([c3, c4], complex))
        b = np.zeros(K + 1, complex)
        b[0], b[1] = f0, fp0
        for n in range(0, K - 1):
            # coefficient of d^n in p2 f'' + p1 f' + p0 f = 0; f'' coefficient k: (k+2)(k+1) b[k+2]
            acc = 0j
            for j in range(1, len(p2)):
                k = n - j
                if 0 <= k and k + 2 <= K:
                    acc += p2[j] * (k + 2) * (k + 1) * b[k + 2]
            for j in range(len(p1)):
                k = n - j
                if 0 <= k and k + 1 <= K:
                    acc += p1[j] * (k + 1) * b[k + 1]
            for j in range(len(p0)):
                k = n - j
                if 0 <= k <= K:
                    acc += p0[j] * b[k]
            b[n + 2] = -acc / (p2[0] * (n + 2) * (n + 1))
        return b

    def radial_jet(self, rjet, f0, fp0, hfac=True):
        """R(r) [optionally times exp(-i W h)] as a jet in r around rjet.val, given f, f' (d/du) at u(r0)."""
        W, chi, s, m = self.W, self.chi, self.s, self.m
        wL, aL = 2 * W, chi / 2
        b = np.sqrt(1 - 4 * aL * aL)
        rp, rm = (1 + b) / 2, (1 - b) / 2
        sigp = (wL * rp - aL * m) / b
        rL = rjet * 0.5
        u = (rL - rp) / (rL - rm)
        expo = 1j * wL * rL + (-1 - s + 1j * wL + 1j * sigp) * J.log(rL - rm) + (-s - 1j * sigp) * J.log(rL - rp)
        if hfac:
            expo = expo - 1j * W * (rjet + 2 * J.log(rjet))
        pref = J.exp(expo)
        u0 = u.val
        bk = self.taylor_u(u0, f0, fp0, rjet.N + 2)
        du = u - u0
        acc = J.Jet.const(0.0, rjet.N)
        for c in bk[::-1]:
            acc = acc * du + c
        return pref * acc


def check():
    """ODE continuation vs forward series at moderate |u|, and jet vs series derivative."""
    chi, beta = 0.692085, -50.0
    w = 0.5291226055429453 - 0.08108688553069798j
    W = w - np.conj(w)
    for s in (2, -2):
        for l in (2, 4):
            A, ls, b = M.spheroidal(s, l, 0, chi * W)
            rad = RadialIn(chi, W, s, 0, A, beta, nterms=3000)
            t = np.array([0.3, 0.45, 0.55])
            fo = rad.integrate(t, u_start=0.25)
            fs = np.array([rad.series(rad.u_of_t(x)) for x in t])
            print("s=%+d l=%d |u|=%s  ODE vs series rel diff f: %s  f': %s" % (s, l, np.round(np.abs(rad.u_of_t(t)), 3),
                  np.array2string(np.abs(fo[:, 0] - fs[:, 0]) / np.abs(fs[:, 0]), precision=1),
                  np.array2string(np.abs(fo[:, 1] - fs[:, 1]) / np.abs(fs[:, 1]), precision=1)))
    # jet check: Taylor of f around u0 vs series at u0 + d
    rad = RadialIn(chi, W, -2, 0, M.spheroidal(-2, 2, 0, chi * W)[0], beta, nterms=3000)
    u0 = rad.u_of_t(0.4)
    f0, fp0 = rad.series(u0)
    bk = rad.taylor_u(u0, f0, fp0, 12)
    d = 0.02 * np.exp(0.7j)
    print("taylor vs series at u0+d: %.2e" % (abs(np.polyval(bk[::-1], d) - rad.series(u0 + d)[0]) / abs(rad.series(u0 + d)[0])))
    # far behaviour: f bounded along beta=-50 up to t=0.999
    t = np.array([0.6, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999])
    fo = rad.integrate(t)
    print("far |f| along the contour:", np.array2string(np.abs(fo[:, 0]), precision=4))


if __name__ == "__main__":
    check()


# ------------------------------------------------------------------ CCK fields of the lip difference
import kerr_np as KN
import reconstruct as RC
import teuk as TK


class LipModes:
    """Horizon-regular Hertz modes l = 2..lmax at (W, m=0) on a contour, with psi4 / psi4bar normalizations."""

    def __init__(self, chi, W, beta_deg, lmax, t_nodes):
        self.chi, self.W, self.beta = chi, W, beta_deg
        self.ls = list(range(2, lmax + 1))
        self.t_nodes = np.array(sorted(set(np.round(t_nodes, 15))))
        self.rad = {}
        self.data = {}
        self.ang = {}
        for l in self.ls:
            Ap, lsp, bp = M.spheroidal(2, l, 0, chi * W)
            Am, lsm, bm = M.spheroidal(-2, l, 0, chi * W)
            self.ang[l] = (lsp, bp, lsm, bm)
            rp = RadialIn(chi, W, 2, 0, Ap, beta_deg, nterms=3000)
            self.rad[l] = (rp, RadialIn(chi, W, -2, 0, Am, beta_deg, nterms=3000))
            self.data[l] = rp.integrate(self.t_nodes)
        self.K4 = {}
        self.K4b = {}

    def fdata(self, l, t0):
        k = int(np.argmin(np.abs(self.t_nodes - t0)))
        assert abs(self.t_nodes[k] - t0) < 1e-12, "node not precomputed"
        return self.data[l][k]

    def fields(self, l, r0, th0, N, f0, fp0):
        """(F4, F4b) raw CCK metrics (lists of jets) at (r0, th0)."""
        K = KN.Kerr(self.chi, r0, th0, N, height=True)
        Kc = KN.Kerr(self.chi, r0, th0, N, conj=True, height=True)
        rp, rm2 = self.rad[l]
        R = rp.radial_jet(K.r, f0, fp0, hfac=True)
        lsp, bp, lsm, bm = self.ang[l]
        S = M.spheroidal_jet(2, 0, lsp, bp, K.th)
        Sc = M.spheroidal_jet(2, 0, lsp, np.conj(bp), K.th)
        F4 = RC.org_metric(Kc, R * Sc, self.W, 0)
        F4b = RC.org_metric(K, R * S, self.W, 0)
        return K, Kc, F4, F4b

    def normalize(self, r0=None, th0=1.1):
        """K4 = rho^-4 psi4[F4] / (R_in,-2 S_-2);  K4b = rhob^-4 psi4bar[F4b] / conj(R_in,-2(conj r) S_-2)."""
        rp0 = 1 + np.sqrt(1 - self.chi ** 2)
        for l in self.ls:
            rp, rm2 = self.rad[l]
            t0 = 0.3
            r0 = 1 / ((1 / rp0) * (1 - t0) * np.exp(1j * np.radians(self.beta) * t0))
            u0 = rp.u_of_t(t0)
            f0, fp0 = rp.series(u0)
            K, Kc, F4, F4b = self.fields(l, r0, th0, 4, f0, fp0)
            p4 = (TK.psi4_jet(K, F4, self.W, 0) * K.rho ** -4).val
            p4b = (TK.psi4_jet(Kc, F4b, self.W, 0) * Kc.rho ** -4).val
            lsp, bp, lsm, bm = self.ang[l]
            Sm = M.spheroidal_jet(-2, 0, lsm, bm, J.Jet.var(th0, 1, 1)).val
            Rm = rm2.radial_jet(J.Jet.var(r0, 0, 1), *rm2.series(u0), hfac=True).val
            # conj(R(conj r)) with the height factor of the conj-world field: reduced value conj(R e^{-iW h})(conj r)
            # equals conj(R(conj r)) e^{-i W h(r)} because W is imaginary-conjugation symmetric here (W = -conj W).
            uc = rm2.u_of_t(t0).conjugate()
            Rmc = np.conj(rm2.radial_jet(J.Jet.var(np.conj(r0), 0, 1), *rm2.series(uc), hfac=True).val)
            self.K4[l] = p4 / (Rm * Sm)
            self.K4b[l] = p4b / (Rmc * np.conj(Sm))
            # psi4 of F4b and psi4bar of F4 must vanish (single helicity)
            z4 = abs((TK.psi4_jet(K, F4b, self.W, 0) * K.rho ** -4).val) / abs(p4b)
            z4b = abs((TK.psi4_jet(Kc, F4, self.W, 0) * Kc.rho ** -4).val) / abs(p4)
            print("l=%d K4 %s K4b %s  cross-helicity %.1e %.1e" % (l, np.round(self.K4[l], 6), np.round(self.K4b[l], 6), z4, z4b), flush=True)


PAIRS = [("B+", "U-"), ("U+", "B-"), ("U+", "U-"), ("B+", "B-")]
CONJ = {0: 0, 1: 1, 2: 3, 3: 2}


def alphas(w1d, lmax):
    """alpha[pair][l] = f0(+88) - f0(-88) from a weyl1d npz (unit pair normalization)."""
    out = {}
    for ip in range(4):
        out[ip] = {l: complex(w1d["f0_%d_%g_%d" % (ip, 88.0, l)]) - complex(w1d["f0_%d_%g_%d" % (ip, -88.0, l)])
                   for l in range(2, lmax + 1)}
    return out


def delta_fields(LM, al, r0, th0, N, t0):
    """Delta h2 for the 4 pairs at node (r0, th0) [contour parameter t0 precomputed]: list of 4 metrics (jets)."""
    acc = [None] * 4
    for l in LM.ls:
        f0, fp0 = LM.fdata(l, t0)
        K, Kc, F4, F4b = LM.fields(l, r0, th0, N, f0, fp0)
        for ip in range(4):
            import os as _os
            mode = _os.environ.get("MIXED_DMODE", "both")
            c4 = al[ip][l] / LM.K4[l]
            c4b = -np.conj(al[CONJ[ip]][l]) / LM.K4b[l]
            if mode == "f4only":
                c4b = 0.0
            elif mode == "f4bonly":
                c4 = 0.0
            term = [[F4[a][b] * c4 + F4b[a][b] * c4b for b in range(4)] for a in range(4)]
            acc[ip] = term if acc[ip] is None else [[acc[ip][a][b] + term[a][b] for b in range(4)] for a in range(4)]
    return acc


def fin_scri(chi, W, l, beta, s=-2):
    """f_in at scri (t -> 1) for the s=-2 horizon-regular solution with f(0)=1, by extrapolation in (1-t)."""
    A = M.spheroidal(s, l, 0, chi * W)[0]
    rad = RadialIn(chi, W, s, 0, A, beta, nterms=3000)
    ts = np.array([0.99, 0.993, 0.996, 0.998])
    f = rad.integrate(ts)[:, 0]
    c = np.polyfit(1 - ts, f, len(ts) - 1)
    return c[-1]


def alphas_scri(w1d, lmax, chi, W, beta):
    """alpha[pair][l] = (f1(+88) - f1(-88)) / f_in(scri): well conditioned for every l."""
    fin = {l: fin_scri(chi, W, l, beta) for l in range(2, lmax + 1)}
    out = {}
    for ip in range(4):
        out[ip] = {l: (complex(w1d["f1_%d_%g_%d" % (ip, 88.0, l)]) - complex(w1d["f1_%d_%g_%d" % (ip, -88.0, l)])) / fin[l]
                   for l in range(2, lmax + 1)}
    return out, fin
