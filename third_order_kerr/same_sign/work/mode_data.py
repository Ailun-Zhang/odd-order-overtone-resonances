"""First-order mode data (QNM frequency, ORG parent normalization) for chi = 0 and chi = 0.692085, n = 0, 1."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import json
from pathlib import Path
import numpy as np
import jets as J
import modes as M
import kerr_np as KN
import parents as PA

DATA = Path(__file__).resolve().parents[1] / "data"
_MD = {}
GUESS0 = {0: 0.3737 - 0.0890j, 1: 0.3467 - 0.2739j, 2: 0.3011 - 0.4783j}


def normalize(md, chi, r0=4.0, th0=1.0, N=5):
    """scoping t_chi0.normalize (copied): unit spherical (2,2) strain of U+ (H-) and B+ (H+)."""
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


HARMONIC_CONTENT_DIR = (_RELEASE_ROOT / 'nr_product_test/harmonic_content') / "work"


def harmonic_content_value(chi, l, m, n, tol=2e-3):
    """QNM from harmonic_content's Leaver caches (qnm_cache_<chi>.csv, read-only) at the nearest spin within tol, else None."""
    import csv
    best = None
    for f in HARMONIC_CONTENT_DIR.glob("qnm_cache_*.csv"):
        try:
            c = float(f.stem.split("_")[-1])
        except ValueError:
            continue
        if abs(c - chi) > tol or (best is not None and abs(c - chi) >= best[0]):
            continue
        for row in csv.DictReader(open(f)):
            if (int(row["l"]), int(row["m"]), int(row["n"])) == (l, m, n):
                best = (abs(c - chi), complex(float(row["Re"]), float(row["Im"])))
                break
    return None if best is None else best[1]


def track_qnm(chi, l, m, n, w0):
    """Kerr (l,m,n) QNM by continuation in spin from the Schwarzschild guess w0, adaptive steps: a step is accepted only
    if the root moved by less than 0.01 + 1.5 dchi from the linear extrapolation and stays prograde (Re w > 0).
    Adaptive steps distinguish the (2,2,2), (4,4,0) and (4,4,1) branches near chi = 0.8578.
    The result is checked against the tabulated quasinormal frequencies when a nearby spin exists."""
    w = M.qnm(0.0, l, m, n, -2, w0)[0]
    c, h, slope = 0.0, 0.01, 0j
    while c < chi - 1e-14:
        h = min(h, chi - c)
        guess = w + slope * h
        wn = M.qnm(float(c + h), l, m, n, -2, guess)[0]
        if abs(wn - guess) < 0.01 + 1.5 * h and wn.real > 0:
            slope = (wn - w) / h
            c, w = c + h, wn
            h = min(0.02, 1.5 * h)
        else:
            h /= 2
            if h < 1e-5:
                raise RuntimeError("QNM tracking failed for (%d,%d,%d) at chi=%.6f" % (l, m, n, c))
    ref = harmonic_content_value(chi, l, m, n)
    if ref is not None and abs(w - ref) > 1e-3:
        raise RuntimeError("QNM (%d,%d,%d) at chi=%g: tracked %s vs harmonic_content %s" % (l, m, n, chi, w, ref))
    return w


def _track_qnm(chi, n):
    """Kerr (2,2,n) QNM (overtones absent from the json files)."""
    w0 = {0: 0.3736716844 - 0.0889623157j, 1: 0.3467109969 - 0.2739148753j, 2: 0.3010534594 - 0.4782769832j}[n]
    return track_qnm(chi, 2, 2, n, w0)


def get_mode(chi, n=0):
    key = (round(chi, 9), n)
    if key in _MD:
        return _MD[key]
    if chi > 0 and n >= 2:
        cache = DATA / ("parents_chi%.4f_n%d.json" % (chi, n))
        if cache.exists():
            d = json.load(open(cache))
            md = PA.Mode(chi, complex(*d["w"]))
            md.cU, md.cB = complex(*d["cU"]), complex(*d["cB"])
        else:
            md = PA.Mode(chi, _track_qnm(chi, n))
            normalize(md, chi)
            json.dump(dict(w=[md.w.real, md.w.imag], cU=[md.cU.real, md.cU.imag], cB=[md.cB.real, md.cB.imag], chi=chi, n=n),
                      open(cache, "w"), indent=1)
        _MD[key] = md
        return md
    if chi > 0:
        # spin-specific parents (second_order warning): scoping file for chi* = 0.692085, second_order make_parents files otherwise
        fn = DATA / ("parents_chi0692.json" if abs(chi - 0.692085) < 1e-9 else "parents_chi%.4f.json" % chi)
        if not fn.exists():                       # read-only fallback: second_order make_parents output
            fn = (_RELEASE_ROOT / 'third_order_kerr/second_order') / "data" / ("parents_chi%.4f.json" % chi)
        d = json.load(open(fn))[str(n)]
        md = PA.Mode(chi, complex(*d["w"]))
        md.cU, md.cB = complex(*d["cU"]), complex(*d["cB"])
    else:
        w, A0, ls0, b0 = M.qnm(0.0, 2, 2, n, -2, GUESS0[n])
        md = PA.Mode(0.0, w)
        normalize(md, 0.0)
    _MD[key] = md
    return md
