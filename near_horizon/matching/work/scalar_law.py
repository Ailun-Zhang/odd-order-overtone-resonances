"""Leading all-linear-matching law for the conformal scalar model.

Remove the remaining small-z Whittaker integral by its two analytic powers.
Use the analytic derivative of the two-connection determinant, independently
of the full grid's jump derivative. No forced-solution inputs enter the law.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv

import numpy as np
from scipy import special

from scalar_completion import HERE, MatchedScalar


def leading(match, e):
    D = 2*e
    q = match.fminus/match.fplus*D**(-match.D)
    c0,c1 = [match.pole_c(n,q) for n in (0,1)]
    nu0=1j*(c0-1)
    pc,nc = match.near_coeff(c1)
    psi=special.digamma
    dn=-1j*(q*pc*(psi(c1)-psi(c1-match.b))-nc*(psi(c1)-psi(c1-match.a)))
    inverse_over_kappa=pc*D**(-match.D)/((1-2*match.h)*match.fplus**2*dn)
    charge_scaled=-(match.m/2)**2/(16*np.pi*nu0.imag)
    return -1j*charge_scaled*inverse_over_kappa, inverse_over_kappa


def main():
    match=MatchedScalar(2)
    with (HERE/"scalar_exterior.csv").open() as f:
        last=list(csv.DictReader(f))[-1]
    z=float(last["r_minus_1"])
    indices=[1-match.h,match.h]
    coeff=[match.fplus,match.fminus]
    tail=sum(-2*a*b*z**(2-i-j)/(2-i-j) for i,a in zip(indices,coeff) for j,b in zip(indices,coeff))
    integral=complex(last["direct_integral"])+tail
    print("synchronous whole-exterior integral",integral,"leading-power addition",tail)
    with (HERE/"scalar_completion.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["degree"]=="26"][::2]
    with (HERE/"scalar_law.csv").open("w",newline="") as stream:
        out=csv.writer(stream)
        out.writerow(("eps whole_integral analytic_scaled_K direct_scaled_K rel_diff "
                      "analytic_inverse_over_kappa exact_inverse_over_kappa rel_inverse_diff period_repeat").split())
        for r in rows:
            e=float(r["eps"])
            scale,inv=leading(match,e)
            actual=complex(r["direct"])
            linear=complex(r["inverse_norm"])/(e/(2*(1+e)))
            dlog=leading(match,e*np.exp(-np.pi/match.delta))[0]-scale
            row=(e,integral,scale*integral,actual,abs(scale*integral/actual-1),
                 inv,linear,abs(inv/linear-1),abs(dlog*integral))
            out.writerow(row)
            print(e, row[2], "full error",row[4],"linear error",row[7])


if __name__=="__main__":
    main()
