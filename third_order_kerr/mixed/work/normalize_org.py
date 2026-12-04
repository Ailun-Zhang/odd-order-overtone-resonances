"ORG parent normalization (unit spherical (2,2) strain for U+ in H- and B+ in H+); copy of t_chi0.normalize without\nt_chi0's import of the helicity RWZ module (so that parents_any.py needs no file outside work/)."
import modes as M
import kerr_np as KN
import parents as PA


def normalize(md, chi, r0=4.0, th0=1.0, N=5):
    K = KN.Kerr(chi, r0, th0, N)
    U = PA.weyl(K, md.Uplus(K), md.w, md.m)
    B = PA.weyl(K, md.Bplus(K), md.w, md.m)
    K4 = U['W4'] / md.teuk4(K).val
    Rm = M.radial_jet(md.w, chi, -2, md.m, md.an_m, K.r).val
    Sp = M.spheroidal_jet(2, md.m, md.lsp, md.bp, K.th).val
    K4p = B['W4p'] / ((K.rho.conj() ** 4).val * Rm * Sp)
    b2m = md.bm[list(md.lsm).index(2)]
    b2p = md.bp[list(md.lsp).index(2)]
    w = md.w
    md.cU = -4 * w * w / (K4 * md.sum_m * b2m)
    md.cB = -4 * w * w / (K4p * md.sum_m * b2p)
    return K4, K4p
