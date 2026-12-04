"""Regular spin -2 Teukolsky parent through first order on the smooth pole.

Use Y = Delta^s exp(i integral K/Delta dr) R_BL, Y(r_+)=1. Derive
and substitute the logarithmic correction into the differentiated radial
ODE. Compare against the unexpanded radial ODE with one-connection
frequencies. Y is a radial curvature variable, not the reconstructed metric.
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
from pathlib import Path
import numpy as np
import sympy as sp
from scipy import integrate, linalg
from spectrum import constants, angular_matrices, SPIN, M
from matching_log import smooth

HERE = Path(__file__).resolve().parent


def correction():
    d,ap,y = sp.symbols('d ap y',real=True)
    p = sp.Rational(1,2)-sp.I*d
    h = sp.Rational(5,2)-sp.I*(2+d)
    eta = 1-((14-ap)/2+16/(-sp.Rational(1,4)-d**2))/(2*d)
    w1 = -sp.I*p/2
    b0 = 3-p-2*sp.I
    slope = 6-4*sp.I-2*h
    db0,db1,db2 = -eta*p,-4*sp.I*(w1+1),-4*sp.I
    dc0,dc1 = -10*sp.I*(w1+1)-(ap-2)*w1,-20*sp.I
    # L[Y0 f]/Y0 = y(1+y) f'' + (b0+slope*y) f', Y0=(1+y)^(-h).
    lin = sp.factor((h*db2-dc1)/slope)
    log = sp.factor((h*db0-dc0)/b0-lin)
    fp = lin+log/(1+y)
    residual = (y*(1+y)*sp.diff(fp,y)+(b0+slope*y)*fp
                -h*(db0+db1*y+db2*y*y)/(1+y)+dc0+dc1*y)
    reduced = sp.factor(residual)
    print('symbolic radial residual:',reduced)
    phase_check = sp.factor(log-(2*sp.I*w1-(eta-1)*p))
    print('log = ingoing-coordinate phase shift minus the MST exponent shift:',phase_check == 0)
    print('linear and logarithmic coefficients:',lin,log)
    assert reduced == 0 and phase_check == 0
    return sp.lambdify((d,ap),(lin,log),'numpy')


def finite(eps, xs, delta, eta):
    s,_ = smooth(eps,0,20,9,delta,eta)
    spin = np.sqrt(1-eps**2)
    rp = 1+eps
    w = (M*spin-1j*eps*s)/(2*rp)
    c = spin*w
    free,u,u2 = angular_matrices(20)
    vals = linalg.eigvals(free-4*c*u-c*c*u2)
    sep = vals[np.argmin(abs(vals-.54))]+c*c-2*M*c
    b0,b1,b2 = 1-SPIN-s,2*(1-SPIN)-4j*w*rp,-4j*eps*w
    c0,c1 = -2*SPIN+1j*(4*SPIN-2)*w*rp-sep,2j*eps*(4*SPIN-2)*w
    coeff = [1.+0j]
    for j in range(27):
        prev = coeff[j-1] if j else 0j
        coeff.append(-((j*(j-1)+j*b1+c0)*coeff[j]+(b2*(j-1)+c1)*prev)/
                     ((j+1)*(j+b0)))
    ystart = .035
    initial = [np.polynomial.polynomial.polyval(ystart,coeff),
               np.polynomial.polynomial.polyval(ystart,np.polynomial.polynomial.polyder(coeff))]
    def rhs(y,v):
        return [v[1],-((b0+b1*y+b2*y*y)*v[1]+(c0+c1*y)*v[0])/(y*(1+y))]
    ys = ((1+eps*eta)*xs-1)/2
    sol = integrate.solve_ivp(rhs,(ystart,ys[-1]),initial,method='DOP853',
                              t_eval=ys,rtol=2.e-13,atol=5.e-15)
    assert sol.success
    return sol.y[0]


if __name__ == '__main__':
    a,ap,d,eta,_ = constants()
    lin,log = correction()(d,ap)
    print('lin, log',lin,log)
    xs = np.array([2.,5.,20.])
    y = (xs-1)/2
    h = 2.5-1j*(2+d)
    leading = (1+y)**(-h)
    deriv = lin*y+log*np.log1p(y)-eta*xs*h/(2*(1+y))
    with (HERE/'parent_radial.csv').open('w',newline='') as f:
        out = csv.writer(f)
        out.writerow(['eps','xprime','predicted_radial_log_derivative','finite_derivative','error'])
        for eps in (.004,.002,.001,.0005):
            numerical = (finite(eps,xs,d,eta)/leading-1)/eps
            for xk,pr,num in zip(xs,deriv,numerical):
                out.writerow((eps,xk,pr,num,abs(pr-num)))
                print(eps,xk,pr,num,abs(pr-num))
