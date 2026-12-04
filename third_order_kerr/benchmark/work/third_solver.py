'Third-order (or any order) sourced Teukolsky s=-2 solve at a single complex frequency W and azimuthal number m on a\ncomplex radial contour, spheroidal projection with spherical mixing, and spherical strains at scri.'
import numpy as np
import jets as J
import modes as M
import radial_m0 as RM


class Grid:
    """Nodes: N Chebyshev-Gauss points in t (those with |u| < ucut are not evaluated), plus naux auxiliary radii
    (Chebyshev in t) between |u| = ucut and |u| = umax.  The fill (which nodes are replaced by an extrapolating fit, which
    data are fitted) is chosen at solve time: default fill = (ufill, ufit_hi, nfit)."""

    def __init__(self, chi, beta, N, nth, ucut=0.03, umax=0.7, naux=36, ufill=0.08, ufit_hi=0.5, nfit=11):
        self.chi, self.beta_deg, self.N, self.nth = chi, beta, N, nth
        pa = RM.Path(chi, beta, N)
        self.pa = pa
        self.ucut, self.umax, self.naux = ucut, umax, naux
        self.fill = (max(ufill, ucut), ufit_hi, nfit)
        self.u_node = np.abs(pa.u)
        self.near = self.u_node < ucut                       # not evaluated
        tt = np.linspace(0, 1, 40001)
        Rt = (1 / pa.rp) * (1 - tt) * np.exp(1j * pa.beta * tt)
        ut = np.abs((1 - pa.rp * Rt) / (1 - pa.rm * Rt))
        self.ta = tt[np.argmax(ut >= ucut)]
        self.tb = tt[np.argmax(ut >= umax)]
        k = np.arange(naux)
        self.t_aux = self.ta + (self.tb - self.ta) * (1 - np.cos(np.pi * k / (naux - 1))) / 2
        self.R_aux = (1 / pa.rp) * (1 - self.t_aux) * np.exp(1j * pa.beta * self.t_aux)
        self.r_aux = 1 / self.R_aux
        self.u_aux = np.abs((1 - pa.rp * self.R_aux) / (1 - pa.rm * self.R_aux))
        self.r_far = pa.r[~self.near]
        x, wq = np.polynomial.legendre.leggauss(nth)
        self.th, self.wq = np.arccos(x), wq
        self.nfar = int(np.sum(~self.near))

    def radii(self):
        """Radii at which the provider must evaluate Q (far nodes first, then auxiliary nodes)."""
        return np.concatenate([self.r_far, self.r_aux])

    def points(self):
        return [(r0, t0) for r0 in self.radii() for t0 in self.th]

    def _aux_path(self):
        class _P:
            pass
        aux = _P()
        aux.chi, aux.rp, aux.rm, aux.r = self.chi, self.pa.rp, self.pa.rm, self.r_aux
        aux.u = (1 - self.pa.rp * self.R_aux) / (1 - self.pa.rm * self.R_aux)
        return aux


DEFAULT_VARIANTS = [(0.06, 0.5, 11), (0.10, 0.5, 11), (0.08, 0.6, 13), (0.08, 0.4, 9)]


def spheroidal_values(s, l, m, c, th):
    A, ls, b = M.spheroidal(s, l, m, c)
    S = np.array([M.spheroidal_jet(s, m, ls, b, J.Jet.var(t, 1, 1)).val for t in th])
    return A, ls, b, S


def solve(grid, W, m, Q, lmax=8, return_details=False, fill=None, variants=None):
    """Q: array [len(grid.radii()), nth, nch] (or [.., nth]).  Returns H [nch, lmax+1] (spherical L = 0..lmax, m)
    and a details dict: per-l f(1), f(-1), |g| at the 3 outermost nodes (log test), fit residual, and dH_fit =
    max |H - H_variant| over the alternative near-horizon fills (ufill, ufit_hi, nfit) in `variants`
    (BL/Kinnersley sources lose precision ~|u|^-6 near H+; dH_fit is the error bar of the fill).
    fill = (ufill, ufit_hi, nfit): nodes with |u| < ufill take a Chebyshev fit in t of the radial source, fitted to all
    evaluated data (far nodes and auxiliary radii) with ufill <= |u| <= ufit_hi."""
    Q = np.asarray(Q)
    squeeze = Q.ndim == 2
    if squeeze:
        Q = Q[:, :, None]
    nch = Q.shape[2]
    chi = grid.chi
    pa = grid.pa
    nfar = grid.nfar
    fill = grid.fill if fill is None else fill
    variants = DEFAULT_VARIANTS if variants is None else variants
    allfills = [fill] + [v for v in variants if tuple(v) != tuple(fill)]
    Qfar, Qaux = Q[:nfar], Q[nfar:]
    Phi, lnfac = pa.Phi_and_lnP(W, -2, m)
    Phi_a, lnfac_a = RM.Path.Phi_and_lnP(grid._aux_path(), W, -2, m)
    Hs = [np.zeros((nch, lmax + 1), complex) for _ in allfills]
    det = dict(f1={}, gscri={}, fitres={}, f0={})
    lmin = max(2, abs(m))
    t_far, u_far = pa.t[~grid.near], grid.u_node[~grid.near]
    for l in range(lmin, lmax + 1):
        A, ls, b, Sl = spheroidal_values(-2, l, m, chi * W, grid.th)
        norm = np.sum(grid.wq * Sl * Sl)
        Tl_far = np.einsum('rtc,t->rc', Qfar, grid.wq * Sl) / norm
        Tl_aux = np.einsum('rtc,t->rc', Qaux, grid.wq * Sl) / norm
        cs = M.leaver_c(W, chi, -2, m, A)
        Aop = pa.operator(cs)
        g_far = -4 * np.pi * Tl_far * (np.exp(lnfac[~grid.near]) / Phi[~grid.near])[:, None]
        g_aux = -4 * np.pi * Tl_aux * (np.exp(lnfac_a) / Phi_a)[:, None]
        t_dat = np.concatenate([t_far, grid.t_aux])
        u_dat = np.concatenate([u_far, grid.u_aux])
        g_dat = np.concatenate([g_far, g_aux], axis=0)
        for iv, fl in enumerate(allfills):
            ufill, uhi, nf = fl[:3]
            uw = fl[3] if len(fl) > 3 else None        # optional weighted fit: w = min(1, (|u|/uw)^6)
            ufill = max(ufill, grid.ucut)
            g = np.zeros((grid.N, nch), complex)
            g[~grid.near] = g_far
            repl = grid.u_node < ufill
            lo = ufill if uw is None else grid.ucut
            sel = (u_dat >= lo * (1 - 1e-12)) & (u_dat <= uhi * (1 + 1e-12))
            wts = np.ones(int(np.sum(sel))) if uw is None else np.minimum(1.0, (u_dat[sel] / uw) ** 6)
            ta, tb = t_dat[sel].min(), t_dat[sel].max()
            xs = (2 * t_dat[sel] - (ta + tb)) / (tb - ta)
            xn = (2 * pa.t[repl] - (ta + tb)) / (tb - ta)
            nfv = min(nf, int(np.sum(sel)) - 3)
            fitres = np.zeros(nch)
            if np.any(repl):
                for c in range(nch):
                    ga = g_dat[sel, c]
                    cr = np.polynomial.chebyshev.chebfit(xs, ga.real, nfv, w=wts)
                    ci = np.polynomial.chebyshev.chebfit(xs, ga.imag, nfv, w=wts)
                    fit = np.polynomial.chebyshev.chebval(xs, cr) + 1j * np.polynomial.chebyshev.chebval(xs, ci)
                    fitres[c] = np.max(wts * np.abs(fit - ga)) / max(np.max(np.abs(ga)), 1e-300)
                    g[repl, c] = np.polynomial.chebyshev.chebval(xn, cr) + 1j * np.polynomial.chebyshev.chebval(xn, ci)
            F = np.linalg.solve(Aop, g)
            f1 = np.array([RM.bary_eval(pa.x, pa.wb, F[:, c], 1.0) for c in range(nch)])
            for L, bL in zip(ls, b):
                if L <= lmax:
                    Hs[iv][:, int(L)] += f1 / (4 * W * W) * bL
            if iv == 0:
                det['f1'][l] = f1
                det['f0'][l] = np.array([RM.bary_eval(pa.x, pa.wb, F[:, c], -1.0) for c in range(nch)])
                det['gscri'][l] = np.abs(g[-3:, :])
                det['fitres'][l] = fitres
    H = Hs[0]
    det['H_variants'] = Hs[1:]
    det['dH_fit'] = np.max([np.max(np.abs(H - x), axis=1) for x in Hs[1:]], axis=0) if len(Hs) > 1 else np.zeros(nch)
    det['fills'] = allfills
    if squeeze:
        H = H[0]
    return (H, det) if return_details else H


def check_contour(W, beta):
    """scoping rule: for Re W > 0 the contour must satisfy beta < arg(W) (degrees)."""
    return beta < np.degrees(np.angle(W))
