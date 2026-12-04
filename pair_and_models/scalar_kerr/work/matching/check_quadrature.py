"""Independent direct quadrature of the matched Green residue at sample phases.

Evaluate Gauss functions with mpmath, subtract the two low-horizon terms,
and integrate in logarithmic coordinates using composite Gauss quadrature.
This path avoids the two-endpoint series product used in leading_cycle.py.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path

import mpmath as mp
import numpy as np
from scipy import special as sp

from leading_cycle import MatchedScalar, DATA


def check(m, eps, nodes=16, cutoff=42, segment=2):
    ref = MatchedScalar(m)
    delta = mp.mpf(str(ref.delta))
    h = mp.mpf("0.5")+mp.j*delta
    a, b, D = h-mp.j*m, 1-h-mp.j*m, 2*h-1
    fplus = mp.exp(mp.j*m/2)*(-mp.j*m)**(-mp.j*m+h)*mp.gamma(-D)/mp.gamma(b)
    fminus = mp.exp(mp.j*m/2)*(-mp.j*m)**(-mp.j*m+1-h)*mp.gamma(D)/mp.gamma(a)
    reflection = fminus/fplus*(2*eps)**(-D)
    def near(c):
        return (mp.gamma(c)*mp.gamma(D)*mp.rgamma(a)*mp.rgamma(c-b),
                mp.gamma(c)*mp.gamma(-D)*mp.rgamma(b)*mp.rgamma(c-a))
    def det(c):
        plus, minus = near(c)
        return reflection*plus-minus
    c0,c1 = (mp.findroot(det, (a-n, a-n+mp.mpc("0.0002","-0.0003"))) for n in (0,1))
    nu0, nu1 = mp.j*(c0-1), mp.j*(c1-1)
    nuc = 2*nu0-nu0.conjugate()
    cc = 1-mp.j*nuc
    def integrals(c):
        def polys(u):
            p = mp.hyp2f1(c0-a,b,c0,u)
            p1 = mp.hyp2f1(c-a,b,c,u)
            dp = (c0-a)*b/c0*mp.hyp2f1(c0-a+1,b+1,c0+1,u)
            prod = p*p*p.conjugate()
            dprod = 2*p*dp*p.conjugate()+p*p*dp.conjugate()
            value = (1-u)**(1-2*h)*p1*prod
            deriv = (1-u)**(2-2*h)*p1*((m+mp.j*(2-h))*prod-mp.j*(1-u)*dprod)
            return value, deriv
        low = polys(mp.mpf(0))
        slope = [mp.diff(lambda u:polys(u)[j], 0) for j in (0,1)]
        sums = [lo*(mp.mpf("0.5")**c/c)+sl*(mp.mpf("0.5")**(c+1)/(c+1))
                for lo,sl in zip(low,slope)]
        # The integrand after subtracting 1+u G'(0) vanishes exponentially.
        roots, weights = sp.roots_legendre(nodes)
        for start in range(0, cutoff, segment):
            for z,w in zip(roots,weights):
                t = mp.mpf(str(start+segment*(1+z)/2))
                jweight = mp.mpf(str(segment*w/2))
                v = mp.exp(-t)/2
                l = polys(v)
                r = polys(1-v)
                for j in (0,1):
                    sums[j] += jweight*(v**c*(l[j]-low[j]-slope[j]*v)
                                        + v*(1-v)**(c-1)*r[j])
        return sums
    i1,j1 = integrals(c1)
    ic,_ = integrals(cc)
    plus0 = near(c0)[0]
    pref = abs(fplus)**2/(4*(1-2*h)*plus0*abs(plus0)**2)
    dq = -mp.j*mp.diff(det,c1)
    nu_d = nuc-nu1
    Q, Q0 = mp.mpf(str(ref.qsigma)),mp.mpf(str(ref.q0))
    comp = ref.calculate(np.log(2*float(eps)))
    values = {"Kres":pref*Q*i1/dq, "physical_delta_z":pref*Q*ic*nu_d/det(cc),
              "derivative_frozen_Kres":pref*Q0*j1*nu_d/(6*dq), "I":i1, "J_der":j1}
    row = {"ell_m":m,"epsilon":float(eps),"mp_dps":mp.mp.dps,"cutoff":cutoff,"nodes_per_segment":nodes,
           "segment_width":segment,"angular_delta_from_double":float(delta)}
    for name,val in values.items():
        row[name+"_direct_re"] = float(val.real)
        row[name+"_direct_im"] = float(val.imag)
        row[name+"_series_relative_error"] = abs(complex(val)-comp[name])/abs(val)
    return row


def main():
    mp.mp.dps = 55
    rows = []
    for m,eps in [(2,"0.001"), (2,"0.00001"), (3,"0.00001")]:
        row = check(m,mp.mpf(eps))
        rows.append(row)
        print(m,eps,{key:mp.nstr(val,5) for key,val in row.items() if "error" in key}, flush=True)
    with (DATA/"matched_quadrature_checks.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

