"""Single-helicity first-order parents of the (2,2,n) Kerr QNM in the ORG (Kinnersley tetrad, (+,-,-,-), M=1).

  B+ = cB * S^dag Psi_q          Psi_q = R_{+2}(r; w, 2) S_{+2}(th; 2, a w) e^{-i w t + 2 i phi}   (H+ helicity)
  U+ = cU * conj(S^dag Psi_m)    Psi_m = R_{+2}(r; -w*, -2) S_{+2}(th; -2, -a w*) e^{+i w* t - 2 i phi} (H- helicity)
  U- = conj(B+) = q~ (mirror QNM),  B- = conj(U+).
Normalization: spherical (2,2) projection of r(h_+ - i h_x) of U+ equals 1 (KY's A_q = 1), and of r(h_+ + i h_x)
of B+ onto +2Y22 equals 1 (nonprecessing reflection symmetry), so U+ + B+ -> unit-strain polar parent at chi -> 0.
Strain from W4 = dR_abcd n^a mb^b n^c mb^d = (1/2) d_u^2 (h_+ - i h_x) at scri (derived for this signature).
"""
import numpy as np
import jets as J
import modes as M
import kerr_np as KN
import reconstruct as RC


class Mode:
    def __init__(self, chi, w, l=2, m=2, nterms=2500):
        self.chi, self.w, self.l, self.m = chi, w, l, m
        wm = -np.conj(w)
        self.wm = wm
        # Hertz potentials (s=+2) at (w, m) and (-w*, -m)
        self.Ap, self.lsp, self.bp = M.spheroidal(2, l, m, chi * w)
        self.Apm, self.lspm, self.bpm = M.spheroidal(2, l, -m, chi * wm)
        self.an_p, e1 = M.leaver_coeffs(w, chi, 2, m, self.Ap, nterms)
        self.an_pm, e2 = M.leaver_coeffs(wm, chi, 2, -m, self.Apm, nterms)
        # psi4-type Teukolsky functions (s=-2) at (w, m) and helicity-plus angular function
        self.Am, self.lsm, self.bm = M.spheroidal(-2, l, m, chi * w)
        self.an_m, e3 = M.leaver_coeffs(w, chi, -2, m, self.Am, nterms)
        self.cf = (abs(e1), abs(e2), abs(e3))
        self.sum_m = np.sum(self.an_m)          # R_{-2} -> (r/2)^3 e^{i w r*} sum_m
        self.cU = 1.0
        self.cB = 1.0

    def psi_q(self, K):
        return M.radial_jet(self.w, self.chi, 2, self.m, self.an_p, K.r) * M.spheroidal_jet(2, self.m, self.lsp, self.bp, K.th)

    def psi_mirror(self, K):
        return M.radial_jet(self.wm, self.chi, 2, -self.m, self.an_pm, K.r) * M.spheroidal_jet(2, -self.m, self.lspm, self.bpm, K.th)

    def Bplus(self, K):
        h = RC.org_metric(K, self.psi_q(K), self.w, self.m)
        return [[x * self.cB for x in row] for row in h]

    def Uplus(self, K):
        h = RC.org_metric(K, self.psi_mirror(K), self.wm, -self.m)
        return [[x.conj() * self.cU for x in row] for row in h]

    def teuk4(self, K):
        """rho^4 R_{-2} S_{-2} (the psi4 mode shape, no phase factor)."""
        return (K.rho ** 4) * M.radial_jet(self.w, self.chi, -2, self.m, self.an_m, K.r) * M.spheroidal_jet(-2, self.m, self.lsm, self.bm, K.th)


def weyl(K, h, W, m):
    dR, box, U = KN.lin_ricci(K, h, W, m)
    Rd = KN.lin_riemann_down(K, h, U)
    l, n, mm, mb = [np.array([x.val for x in v]) for v in (K.l_u, K.n_u, K.m_u, K.mb_u)]
    W4 = KN.contract4(Rd, n, mb, n, mb)       # H- helicity
    W4p = KN.contract4(Rd, n, mm, n, mm)      # H+ helicity
    W0 = KN.contract4(Rd, l, mm, l, mm)
    return dict(ricci=np.abs(dR).max() / np.abs(box).max(), W4=W4, W4p=W4p, W0=W0, box=np.abs(box).max())


def _sph_jet(s, m, ls, b, th):
    return M.spheroidal_jet(s, m, ls, b, th)


def four(md, K, Kc):
    """The four single-helicity parents as ANALYTIC functions (valid at complex r), with mode numbers.
    K: normal world, Kc: conj world (same point, same height flag). Returns {name: (h, W, m)}."""
    hf = K.height
    w, wm, m = md.w, md.wm, md.m
    Rq = M.radial_jet(w, md.chi, 2, m, md.an_p, K.r, hf)        # R_{+2}(r; w, m)
    Rm = M.radial_jet(wm, md.chi, 2, -m, md.an_pm, K.r, hf)     # R_{+2}(r; -w*, -m)
    Sq = _sph_jet(2, m, md.lsp, md.bp, K.th)                    # S_{+2}(th; m, a w)
    Sm = _sph_jet(2, -m, md.lspm, md.bpm, K.th)                 # S_{+2}(th; -m, -a w*)
    Sq_c = _sph_jet(2, m, md.lsp, np.conj(md.bp), K.th)          # conj(S_q) for real theta
    Sm_c = _sph_jet(2, -m, md.lspm, np.conj(md.bpm), K.th)       # conj(S_m)
    out = {}
    hB = RC.org_metric(K, Rq * Sq, w, m)
    out["B+"] = ([[x * md.cB for x in row] for row in hB], w, m)
    hU = RC.org_metric(Kc, Rq * Sm_c, w, m)
    out["U+"] = ([[x * md.cU for x in row] for row in hU], w, m)
    hUm = RC.org_metric(Kc, Rm * Sq_c, wm, -m)
    out["U-"] = ([[x * np.conj(md.cB) for x in row] for row in hUm], wm, -m)
    hBm = RC.org_metric(K, Rm * Sm, wm, -m)
    out["B-"] = ([[x * np.conj(md.cU) for x in row] for row in hBm], wm, -m)
    return out
