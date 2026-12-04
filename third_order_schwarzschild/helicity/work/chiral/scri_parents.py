"""Outgoing asymptotic parents on a Bondi LaurentSphere (x=1/r), both parities, and shear helicity readout."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import numpy as np
from numpy.polynomial import polynomial as poly
import parents as PA
from bondi import LaurentSphere, outgoing_parent
from projections import sphere
from radial import reconstruction


def outgoing_odd(space, w, scale, degree=12):
    rate = -1j*w
    x = poly.Polynomial([0, 1]); f = 1-2*x
    vnum = f*x**2*(6-6*x)
    def dstar(a):
        return -x*x*f*a.deriv()
    def residual(a):
        return dstar(dstar(a)) - 2*rate*dstar(a) - vnum*a
    coeff = [scale/np.sqrt(6)]
    for k in range(1, degree+1):
        a = residual(poly.Polynomial(coeff))
        coeff.append(-a.coef[k+1]/(2*rate*k))
    return poly.polyval(space.x, coeff), poly.polyval(space.x, poly.polyder(coeff))*(-space.x**2)


def first_any(space, kind, label, degree=None):
    """Return (P, h_outgoing, xi, bondi) for one single-parity parent; P is the factored master series."""
    w = PA.FREQ[label]; m = PA.emm(label); rate = -1j*w
    f = space.f; r = space.r
    deg = space.parent_degree if degree is None else degree
    hs = sphere(2, m)(space.u)
    h = np.zeros_like(space.g0())
    if kind == "E":
        p, pr = outgoing_parent(space, False, deg, w)
        if label.startswith("c"):   # outgoing_parent normalization is real-analytic in w: same as conj series
            pass
        raw = reconstruction()(r, w, p, pr-rate*p/f)
        h0, h1, h2, r2k = raw[::3]
        y = hs[0]
        h[:, :, 0, 0] = h0[:, None]*y
        h[:, :, 0, 1] = h[:, :, 1, 0] = (h1+h0/f)[:, None]*y
        h[:, :, 1, 1] = (h2+2*h1/f+h0/f**2)[:, None]*y
        h[:, :, 2:, 2:] = r2k[:, None, None, None]*y[:, None, None]*space.omega
    else:
        scale = PA.ODD_SCALE if not label.startswith("c") else np.conj(PA.ODD_SCALE)
        p, pr = outgoing_odd(space, w, scale, deg)
        raw = PA.odd_reconstruction()(r, w, p, pr-rate*p/f)
        ht, hr = raw[0], raw[3]
        for a, vec in enumerate((hs[3], hs[4]), 2):
            h[:, :, 0, a] = h[:, :, a, 0] = ht[:, None]*vec
            h[:, :, 1, a] = h[:, :, a, 1] = (hr+ht/f)[:, None]*vec
    xi, b = space.to_bondi(h, rate, m)
    return p, h, xi, b


def shear_helicity(space, field, l, m):
    """(H-, H+, cfE, cfB) of the r^1 part of g_AB in a Bondi-frame field at (l, m)."""
    hs = sphere(l, m)(space.u)
    C = space.coeff(field[:, :, 2:, 2:], -1)
    factor = l*(l+1)*(l-1)*(l+2)/2
    cf = []
    for col in (5, 8):
        y = np.empty_like(space.omega, dtype=complex)
        y[:, 0, 0], y[:, 0, 1], y[:, 1, 0], y[:, 1, 1] = hs[col], hs[col+1], hs[col+1], hs[col+2]
        con = np.einsum("xab,xbc,xcd,xda->x", space.inv_omega, C, space.inv_omega, y.conj())
        cf.append(np.sum(2*np.pi*space.w*con)/factor)
    nrm = np.sqrt(2*factor)/2
    return nrm*(cf[0]-1j*cf[1]), nrm*(cf[0]+1j*cf[1]), cf[0], cf[1]


if __name__ == "__main__":
    s = LaurentSphere(.023, 44, 14)
    for kind in "EO":
        for lab in ("0", "c0", "1"):
            _, _, _, b = first_any(s, kind, lab)
            Hm, Hp, ce, cb = shear_helicity(s, b, 2, PA.emm(lab))
            print(kind, lab, "H-", np.round(Hm, 10), "H+", np.round(Hp, 10), "cfE", np.round(ce, 10), "cfB", np.round(cb, 10))
