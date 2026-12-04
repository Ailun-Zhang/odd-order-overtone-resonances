"""Test the benchmarks by a continued fraction and independently by ODE shooting."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import math
import sys
from pathlib import Path

from near_extremal import DATA, complex_root, shooting_residual

sys.path.insert(0, str(Path(__file__).resolve().parent/"solver"))
from leaver import solve


if __name__ == "__main__":
    refs = [(0.,0,.373672-.088962j), (0.,1,.346711-.273915j),
            (0.,2,.301053-.478277j), (.9,0,.6716-.0649j)]
    with (DATA/"reference_checks.csv").open("w",newline="") as fp:
        out = csv.writer(fp)
        out.writerow("chi n given_re given_im CF_re CF_im ODE_re ODE_im abs_CF_minus_ODE".split())
        for chi,n,given in refs:
            eps = math.sqrt((1-chi)*(1+chi))
            cf,_ = solve(2,2,n,chi,given,N=1000)
            fun = lambda nu: shooting_residual(2,2,eps,nu,tol=7e-13,ray=90,xm=.84)
            nu = complex_root(fun,2*(given-1)/eps,2e-8)
            ode = 1+eps*nu/2
            out.writerow([chi,n,given.real,given.imag,cf.real,cf.imag,ode.real,ode.imag,
                          abs(cf-ode)])
