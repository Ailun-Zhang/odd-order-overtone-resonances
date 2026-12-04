'General (l, m, n) first-order Kerr QNM parents for second- and third-order sources (keys "220", "221", "320", "440", ...).'
import json
import numpy as np
import modes as M
import parents as PA
import kerr_np as KN
import mode_data as MDd

DATA = MDd.DATA
SCHW = {(2, 0): 0.3736716844 - 0.0889623157j, (2, 1): 0.3467109969 - 0.2739148753j, (2, 2): 0.3010534594 - 0.4782769832j,
        (3, 0): 0.5994432884 - 0.0927030479j, (4, 0): 0.8091783775 - 0.0941640507j, (5, 0): 1.0122987 - 0.0952011j,
        (6, 0): 1.2123 - 0.0957j, (4, 1): 0.7964 - 0.2844j, (4, 2): 0.7717 - 0.4799j, (3, 1): 0.5826 - 0.2813j}
_C = {}


def parse(key):
    key = str(key)
    return int(key[0]), int(key[1]), int(key[2:])


def track(chi, l, m, n):
    return MDd.track_qnm(chi, l, m, n, SCHW[(l, n)])


def normalize(md, chi, r0=4.0, th0=1.0, N=5):
    """mode_data.normalize generalized to the parent's own l (b_l) and the (-1)^(l+m) mirror sign of B+."""
    K = KN.Kerr(chi, r0, th0, N)
    U = PA.weyl(K, md.Uplus(K), md.w, md.m)
    B = PA.weyl(K, md.Bplus(K), md.w, md.m)
    K4 = U['W4'] / md.teuk4(K).val
    Rm = M.radial_jet(md.w, chi, -2, md.m, md.an_m, K.r).val
    Sp = M.spheroidal_jet(2, md.m, md.lsp, md.bp, K.th).val
    K4p = B['W4p'] / ((K.rho.conj() ** 4).val * Rm * Sp)
    blm = md.bm[list(md.lsm).index(md.l)]
    blp = md.bp[list(md.lsp).index(md.l)]
    w = md.w
    md.cU = -4 * w * w / (K4 * md.sum_m * blm)
    md.cB = (-1) ** (md.l + md.m) * (-4 * w * w / (K4p * md.sum_m * blp))
    return K4, K4p


def get(chi, key):
    l, m, n = parse(key)
    if (l, m) == (2, 2):
        return MDd.get_mode(chi, n)
    ck = (round(chi, 9), l, m, n)
    if ck in _C:
        return _C[ck]
    cache = DATA / ("parents_chi%.4f_l%dm%dn%d.json" % (chi, l, m, n))
    if cache.exists():
        d = json.load(open(cache))
        md = PA.Mode(chi, complex(*d["w"]), l=l, m=m)
        md.cU, md.cB = complex(*d["cU"]), complex(*d["cB"])
    else:
        md = PA.Mode(chi, track(chi, l, m, n), l=l, m=m)
        normalize(md, chi)
        json.dump(dict(w=[md.w.real, md.w.imag], cU=[md.cU.real, md.cU.imag], cB=[md.cB.real, md.cB.imag], chi=chi, l=l, m=m, n=n),
                  open(cache, "w"), indent=1)
    _C[ck] = md
    return md


def E(chi, key, K, Kc):
    """Parent field E = U+ + B+ as an analytic (h, w, m) triple (jets from K, Kc as in parents.four)."""
    md = get(chi, key)
    p = PA.four(md, K, Kc)
    return ([[p["U+"][0][i][j] + p["B+"][0][i][j] for j in range(4)] for i in range(4)], md.w, md.m)


def UB(chi, key, K, Kc):
    md = get(chi, key)
    p = PA.four(md, K, Kc)
    return p["U+"], p["B+"]
