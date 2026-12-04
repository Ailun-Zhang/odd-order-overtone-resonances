"""Analytic smooth inner numerator and its finite-radius tests. Q includes all placements."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import os
os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import csv
import mpmath as mp
from radial import WORK, Rung, MatchedScalar, integrate_mode
import numpy as np


def beta_result():
    mp.mp.dps = 46
    zero, one = Rung(0,0), Rung(0,1)
    match = MatchedScalar(2)
    q, t = match.qsigma, match.q0
    p = mp.mpc(zero.p)
    C, B = 1-mp.mpc(one.h), 2*p
    # Evaluate k from the indicial relation at the same precision as C and B.
    k = -(C+B)/C
    def polynomial(a,b):
        return mp.beta(a,b)+k*mp.beta(a+1,b)
    reg = polynomial(C,B)
    # d/dB (1-u)^(B-1) = -log(1+y) times the original weight.
    y0 = mp.beta(C+1,B-1)
    yp = polynomial(C+1,B-1)
    logu = mp.diff(lambda a: polynomial(a,B),C)
    logz = -mp.diff(lambda b: polynomial(C,b),B)
    poly_parent = 2*zero.lin+zero.lin.conjugate()
    v = (one.lin*y0+one.rat*mp.beta(C+1,B+0)
         +(poly_parent-4j+4*t/q)*yp
         -one.dh*logu+2*(1-zero.eta)*(p+1)*logz)
    raw = q*v
    tail = q*(one.lin+(1+k)*(poly_parent-4j+4*t/q))
    # Scales out e, not d. The smooth leading denominator has D=-n_minus.
    c1 = complex(C)
    import scipy.special as sp
    dD = -1j*sp.gamma(c1)*sp.gamma(-match.D)/sp.gamma(match.b)
    norm = abs(match.fplus)**2/(4*(1-2*match.h)*dD)
    return complex(reg),complex(raw),complex(tail),complex(norm*raw),complex(norm)


def run():
    with (WORK/"radial_checks.csv").open("w",newline="") as stream:
        out = csv.writer(stream)
        out.writerow("s n eps y leading tangent finite derivative_error".split())
        for s in (0,-2):
            for n in (0,1):
                rung = Rung(s,n)
                print("s,n",s,n,"angle derivative, delta, eta",rung.ap,rung.delta,rung.eta,
                      "k,linear,rational,log",rung.k,rung.lin,rung.rat,rung.log)
                for eps in (.001,.0005,.00025,.000125):
                    h = rung.h+eps*rung.dh
                    _,coeff = rung.ode_coeff(eps,h)
                    ys = np.array([.5,2.,5.])
                    exact = integrate_mode(coeff,ys[-1])(ys)
                    lead,der = rung.leading_and_tangent(ys)
                    for y,l,d,f in zip(ys,lead,der,exact):
                        out.writerow((s,n,eps,y,l,d,f,abs((f-l)/eps-d)))
    print("I0, smooth numerator derivative, coefficient of y^(-2p), R_inner derivative, conversion",
          beta_result())


if __name__ == "__main__":
    run()
