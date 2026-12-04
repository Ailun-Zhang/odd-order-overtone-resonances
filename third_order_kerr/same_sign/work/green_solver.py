'Green-function (variation of parameters) solver for the sourced radial Teukolsky equation on a complex contour,\nsame conventions and source format as third_solver.py.'
import numpy as np
from numpy.polynomial import Polynomial as Pl
import jets as J
import modes as M
import radial_m0 as RM
import third_solver as TS


def fejer1(N):
    """Fejer type-1 weights on the increasing Chebyshev-Gauss nodes x_j of radial_m0.cheb_gauss (interval [-1,1])."""
    j = np.arange(N)
    th = ((2 * j + 1) * np.pi / (2 * N))[::-1]
    w = np.ones(N)
    for k in range(1, N // 2 + 1):
        w -= 2 * np.cos(2 * k * th) / (4 * k * k - 1)
    return 2.0 / N * w


class SubPath:
    """Chebyshev-Gauss nodes on t in (ta, tb) of the scoping path R = (1/r+)(1-t) exp(i beta t)."""

    def __init__(self, chi, beta, ta, tb, N):
        b = np.sqrt(1 - chi * chi)
        self.chi, self.rp, self.rm = chi, 1 + b, 1 - b
        self.beta = np.radians(beta)
        self.ta, self.tb, self.N = ta, tb, N
        x, wb, D = RM.cheb_gauss(N)
        self.x, self.wb = x, wb
        t = ta + (tb - ta) * (x + 1) / 2
        self.t = t
        self.Dt = D * (2.0 / (tb - ta))
        self._geom(t)
        self.fw = fejer1(N) * (tb - ta) / 2          # quadrature weights in t

    def _geom(self, t):
        be, rp, rm = self.beta, self.rp, self.rm
        R = (1 / rp) * (1 - t) * np.exp(1j * be * t)
        Rt = (1 / rp) * (-1 + (1 - t) * 1j * be) * np.exp(1j * be * t)
        Rtt = (1 / rp) * (-2j * be + (1 - t) * (1j * be) ** 2) * np.exp(1j * be * t)
        self.R, self.r = R, 1 / R
        self.rt = -Rt / R ** 2                         # dr/dt
        u = (1 - rp * R) / (1 - rm * R)
        du_dR = -(rp - rm) / (1 - rm * R) ** 2
        d2u_dR2 = -2 * (rp - rm) * rm / (1 - rm * R) ** 3
        self.u, self.ut = u, du_dR * Rt
        self.utt = d2u_dR2 * Rt * Rt + du_dR * Rtt

    def operator(self, a2, a1, a0):
        """a2 f_uu + a1 f_u + a0 f with coefficient arrays at the nodes."""
        u, ut, utt, Dt = self.u, self.ut, self.utt, self.Dt
        Du = np.diag(1 / ut) @ Dt
        Duu = np.diag(1 / ut ** 2) @ (Dt @ Dt - np.diag(utt / ut) @ Dt)
        return np.diag(a2) @ Duu + np.diag(a1) @ Du + np.diag(a0)

    def lnP_lnfac_Phi(self, W, m, r=None):
        class _P:
            pass
        o = _P()
        o.chi, o.rp, o.rm = self.chi, self.rp, self.rm
        o.r = self.r if r is None else r
        o.u = (o.r - self.rp) / (o.r - self.rm)
        Phi, lnfac = RM.Path.Phi_and_lnP(o, W, -2, m)
        lnEh = 1j * W * (o.r + 2 * np.log(o.r))
        return lnEh - lnfac, lnfac, Phi                 # lnP, lnfac, Phi


def phi_coeffs(W, chi, m, A):
    b = np.sqrt(1 - chi * chi)
    rp, rm = 1 + b, 1 - b
    c0, c1, c2, c3, c4 = M.leaver_c(W, chi, -2, m, A)
    p1, q1 = -2j * W * (rp - rm), -4 - 4j * W
    u, om = Pl([0, 1]), Pl([1, -1])
    Au = Pl([c0, c1, c2])
    Nu = u * p1 ** 2 + Au * p1 + om * (u * (2 * p1 + 2 * p1 * q1) + Au * q1) + om ** 2 * (u * (q1 + q1 ** 2) + c3 + c4 * u)
    a0, rem = divmod(Nu, om ** 2)
    a1 = 2 * u * (p1 + q1 * om) + Au
    return a1, a0, abs(rem.coef).max() if len(rem.coef) else 0.0, (c0, c1, c2, c3, c4)


def lnE(W, r, rp, rm):
    return -2j * W * (r - rp) + (-4 - 4j * W) * np.log((r - rm) / (rp - rm))


def dlnE_dr(W, r, rm):
    return -2j * W + (-4 - 4j * W) / (r - rm)


class PhiIn:
    """Horizon-regular homogeneous solution R_in = P E phi, phi(u=0) = 1, by collocation on t in (0,1)."""

    def __init__(self, chi, beta, W, m, A, Nin=64):
        self.sp = SubPath(chi, beta, 0.0, 1.0, Nin)
        a1, a0, self.rem, _ = phi_coeffs(W, chi, m, A)
        sp = self.sp
        u = sp.u
        L = sp.operator(u * (1 - u) ** 2, a1(u), a0(u))
        row0 = (sp.wb / (-1.0 - sp.x)) / np.sum(sp.wb / (-1.0 - sp.x))      # barycentric evaluation at x = -1
        Lm = L.copy()
        rhs = np.zeros(Nin, complex)
        Lm[0] = row0
        rhs[0] = 1.0
        self.phi = np.linalg.solve(Lm, rhs)
        self.dphi_dt = sp.Dt @ self.phi
        self.res = np.linalg.norm(L[1:] @ self.phi) / np.linalg.norm(L[1:]) / np.linalg.norm(self.phi)
        self.phi_inf = RM.bary_eval(sp.x, sp.wb, self.phi, 1.0)

    def at(self, t):
        x0 = 2 * np.asarray(t) - 1
        sp = self.sp
        v = np.array([RM.bary_eval(sp.x, sp.wb, self.phi, xx) for xx in np.atleast_1d(x0)])
        d = np.array([RM.bary_eval(sp.x, sp.wb, self.dphi_dt, xx) for xx in np.atleast_1d(x0)])
        return v, d


class GreenGrid:
    """Near nodes (t in (0,tc)), far nodes (t in (tc,1)), auxiliary radii for the near-horizon fill, theta nodes."""

    def __init__(self, chi, beta, Nnear, Nfar, nth, tc=0.5, ucut=0.03, umax=0.7, naux=24, ufill=0.08, ufit_hi=0.5, nfit=11,
                 Nin=64):
        self.chi, self.beta_deg = chi, beta
        self.near = SubPath(chi, beta, 0.0, tc, Nnear)
        self.far = SubPath(chi, beta, tc, 1.0, Nfar)
        self.tc, self.Nin = tc, Nin
        self.ucut, self.fill = ucut, (max(ufill, ucut), ufit_hi, nfit)
        un = np.abs(self.near.u)
        self.skip = un < ucut                           # near nodes not evaluated
        tt = np.linspace(0, tc, 40001)
        b = np.sqrt(1 - chi * chi)
        rp, rm = 1 + b, 1 - b
        Rt = (1 / rp) * (1 - tt) * np.exp(1j * np.radians(beta) * tt)
        ut = np.abs((1 - rp * Rt) / (1 - rm * Rt))
        ta = tt[np.argmax(ut >= ucut)]
        tb = tt[np.argmax(ut >= umax)] if np.any(ut >= umax) else tc
        k = np.arange(naux)
        self.t_aux = ta + (tb - ta) * (1 - np.cos(np.pi * k / (naux - 1))) / 2
        self.aux = SubPath.__new__(SubPath)
        self.aux.chi, self.aux.rp, self.aux.rm, self.aux.beta = chi, rp, rm, np.radians(beta)
        self.aux._geom(self.t_aux)
        x, wq = np.polynomial.legendre.leggauss(nth)
        self.th, self.wq = np.arccos(x), wq

    def radii(self):
        return np.concatenate([self.near.r[~self.skip], self.aux.r, self.far.r])

    def counts(self):
        return int(np.sum(~self.skip)), len(self.t_aux), self.far.N


def solve_green(gg, W, m, Q, lmax=8, return_details=False, fill=None):
    """Q: [len(gg.radii()), nth, nch] source values (third_solver format).  Returns H [nch, lmax+1] (+ details)."""
    Q = np.asarray(Q)
    squeeze = Q.ndim == 2
    if squeeze:
        Q = Q[:, :, None]
    nch = Q.shape[2]
    chi = gg.chi
    b = np.sqrt(1 - chi * chi)
    rp, rm = 1 + b, 1 - b
    nn, na, nf = gg.counts()
    Qn, Qa, Qf = Q[:nn], Q[nn:nn + na], Q[nn + na:]
    near, far, aux = gg.near, gg.far, gg.aux
    lnPn, lnfacn, Phin = near.lnP_lnfac_Phi(W, m)
    lnPa, lnfaca, Phia = aux.lnP_lnfac_Phi(W, m) if True else None
    lnPf, lnfacf, Phif = far.lnP_lnfac_Phi(W, m)
    fill = gg.fill if fill is None else fill
    ufill, uhi, nfit = fill
    H = np.zeros((nch, lmax + 1), complex)
    det = dict(f1={}, phires={}, f1_parts={})
    lnCW = -(6 + 4j * W) * np.log(2) + 2j * W * rp + (4 + 4j * W) * np.log(rp - rm)
    for l in range(max(2, abs(m)), lmax + 1):
        A, ls, bb, Sl = TS.spheroidal_values(-2, l, m, chi * W, gg.th)
        norm = np.sum(gg.wq * Sl * Sl)
        proj = lambda X: np.einsum('rtc,t->rc', X, gg.wq * Sl) / norm
        Tn, Ta, Tf = proj(Qn), proj(Qa), proj(Qf)
        cs = M.leaver_c(W, chi, -2, m, A)
        # --- near interval: regular particular solution with f_p(tc) = 0 (Leaver variable, g = L_u f)
        gn = np.zeros((near.N, nch), complex)
        gn[~gg.skip] = -4 * np.pi * Tn * (np.exp(lnfacn[~gg.skip]) / Phin[~gg.skip])[:, None]
        ga = -4 * np.pi * Ta * (np.exp(lnfaca) / Phia)[:, None]
        un, ua = np.abs(near.u), np.abs(aux.u)
        repl = un < ufill
        t_dat = np.concatenate([near.t[~gg.skip], gg.t_aux])
        u_dat = np.concatenate([un[~gg.skip], ua])
        g_dat = np.concatenate([gn[~gg.skip], ga], axis=0)
        sel = (u_dat >= ufill * (1 - 1e-12)) & (u_dat <= uhi * (1 + 1e-12))
        ta_, tb_ = t_dat[sel].min(), t_dat[sel].max()
        xs = (2 * t_dat[sel] - (ta_ + tb_)) / (tb_ - ta_)
        xn = (2 * near.t[repl] - (ta_ + tb_)) / (tb_ - ta_)
        nfv = min(nfit, int(np.sum(sel)) - 3)
        for c in range(nch):
            cr = np.polynomial.chebyshev.chebfit(xs, g_dat[sel, c].real, nfv)
            ci = np.polynomial.chebyshev.chebfit(xs, g_dat[sel, c].imag, nfv)
            gn[repl, c] = np.polynomial.chebyshev.chebval(xn, cr) + 1j * np.polynomial.chebyshev.chebval(xn, ci)
        c0, c1, c2, c3, c4 = cs
        u = near.u
        Ln = near.operator(u * (1 - u) ** 2, c0 + c1 * u + c2 * u * u, c3 + c4 * u)
        row1 = (near.wb / (1.0 - near.x)) / np.sum(near.wb / (1.0 - near.x))
        Lm = Ln.copy()
        Lm[-1] = row1
        rhs = gn.copy()
        rhs[-1] = 0.0
        fp = np.linalg.solve(Lm, rhs)
        dfp_dt = near.Dt @ fp
        fp_c = np.array([RM.bary_eval(near.x, near.wb, fp[:, c], 1.0) for c in range(nch)])
        dfp_c = np.array([RM.bary_eval(near.x, near.wb, dfp_dt[:, c], 1.0) for c in range(nch)])
        # --- R_in
        pin = PhiIn(chi, gg.beta_deg, W, m, A, gg.Nin)
        phc, dphc = pin.at(gg.tc)
        phf, _ = pin.at(far.t)
        # geometry at tc
        tcv = np.array([gg.tc])
        spc = SubPath.__new__(SubPath)
        spc.chi, spc.rp, spc.rm, spc.beta = chi, rp, rm, np.radians(gg.beta_deg)
        spc._geom(tcv)
        rc, rtc = spc.r[0], spc.rt[0]
        lnPc, _, _ = spc.lnP_lnfac_Phi(W, m)
        Deltac = rc * rc - 2 * rc + chi * chi
        Gc = np.exp(2 * lnPc[0] + lnE(W, rc, rp, rm) - np.log(Deltac) - lnCW)
        bnd = (Gc / (2j * W * pin.phi_inf)) * (phc[0] * dfp_c / rtc - fp_c * phc[0] * dlnE_dr(W, rc, rm) - fp_c * dphc[0] / rtc)
        # --- far integral
        Deltaf = far.r ** 2 - 2 * far.r + chi * chi
        Gf = np.exp(2 * lnPf + lnE(W, far.r, rp, rm) - np.log(Deltaf) - lnCW)
        integrand = -4 * np.pi * Tf * ((phf / pin.phi_inf) * Gf * np.exp(lnfacf) / Deltaf * far.rt / (2j * W))[:, None]
        I = np.einsum('j,jc->c', far.fw, integrand)
        f1 = I + bnd
        det['f1'][l] = f1
        det['f1_parts'][l] = (I, bnd)
        det['phires'][l] = (pin.res, pin.rem, abs(pin.phi_inf))
        for L, bL in zip(ls, bb):
            if L <= lmax:
                H[:, int(L)] += f1 / (4 * W * W) * bL
    if squeeze:
        H = H[0]
    return (H, det) if return_details else H
