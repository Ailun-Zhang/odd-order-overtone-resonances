"""Independent Teukolsky boundary-value and leading matched-asymptotic checks.

The independent variable eps is primary, so even eps below sqrt(machine_epsilon)
is usable in scaled frequency nu=2*(omega-m/2)/eps. The outgoing solution is
integrated inward from a complex ray. All dimensionful quantities use M=1.
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigvals
from scipy.optimize import root
from scipy.special import loggamma, rgamma


DATA = Path(__file__).resolve().parents[1] / "data"
S = -2


def cosine_matrix(m, last_l):
    ell = np.arange(max(abs(S), abs(m)), last_l + 1, dtype=float)
    up = ell[1:]
    upper = np.sqrt((up**2-m*m)*(up**2-S*S)/(4*up*up-1)) / up
    return ell, np.diag(-S*m/(ell*(ell+1))) + np.diag(upper, 1) + np.diag(upper, -1)


def angular_value(l, m, c, last_l=18):
    # Form X^2 with the l=last_l+1 intermediate state before projecting.
    ell, x = cosine_matrix(m, last_l+1)
    mat = np.diag(ell*(ell+1)-S*(S+1)) + 2*c*S*x-c*c*(x@x)
    vals = eigvals(mat[:-1, :-1], check_finite=False)
    return vals[np.argsort(vals.real)[l-int(ell[0])]]


def matched_nu(eps, m, delta, n):
    """Two-region connection formula, with complex principal log(-i*m)."""
    d = 1j*delta
    lm = math.log(2*m*eps) - .5j*np.pi
    log_rhs = -2*d*lm + 2*(loggamma(2*d)-loggamma(-2*d))
    for s in (S, -S):
        z = .5+s-1j*m
        log_rhs += loggamma(z-d)-loggamma(z+d)
    rhs = np.exp(log_rhs)
    base = -delta-1j*(n+.5)
    perturbation = 1j*(-1)**n*rhs*np.exp(-loggamma(2*d-n))/math.factorial(n)

    def residual(nu):
        u = .5-1j*(nu+delta)
        return np.exp(loggamma(u+2*d))*rgamma(u)-rhs

    nu = complex_root(residual, base+perturbation, threshold=2e-12)
    return nu, perturbation


def complex_root(fun, guess, threshold):
    def realfun(vals):
        value = fun(complex(*vals))
        return [value.real, value.imag]
    sol = root(realfun, [guess.real, guess.imag], tol=2e-11)
    if np.linalg.norm(sol.fun) > threshold:
        raise RuntimeError(f"root residual {sol.fun}, at {sol.x}")
    return complex(*sol.x)


def horizon_derivative(q, omega, eps, lam, y0, order=24):
    p = -S-.5j*q
    rp = 1+eps
    k = np.array([q/2, 2*rp*omega, 2*eps*omega])
    potential = np.convolve(k, k)
    potential[:4] -= 1j*S*np.convolve([1., 2.], k)
    potential[:4] += np.convolve([0., 1., 1.], [4j*S*omega*rp-lam, 8j*S*omega*eps])
    coeff = np.zeros(order+1, complex)
    coeff[0] = 1
    for n in range(1, order+1):
        value = 0j
        for j in range(1, min(4, n)+1):
            u = p+n-j
            f = potential[j]
            if j < 3:
                f += (3-j)*u*(u-1)+(4-j)*(S+1)*u
            value += f*coeff[n-j]
        coeff[n] = -value/(n*(n+2*p+S))
    terms = coeff*y0**np.arange(order+1)
    return p+sum(np.arange(order+1)*terms)/sum(terms)


def shooting_residual(l, m, eps, nu, tol=6e-12, ray=42., xm=1., y0=.04, order=24):
    a = math.sqrt((1-eps)*(1+eps))
    rp = 1+eps
    omega = m/2+eps*nu/2
    q = m*(1+eps/(1+a))+(1+eps)*nu
    c = a*omega
    lam = angular_value(l, m, c)+c*c-2*m*c
    g0 = horizon_derivative(q, omega, eps, lam, y0, order=order)
    x0 = 2*eps*y0

    def interior(u, state):
        x = x0*math.exp(u)
        t = x/(x+2*eps)
        h = (1+t)/2
        k = (eps*q+omega*(2*rp+x)*x)/(x+2*eps)
        pot = k*k-2j*S*h*k+t*(4j*S*omega*(rp+x)-lam)
        r, du = state
        return [du, -(2*(S+1)*h-1)*du-pot*r]

    ins = solve_ivp(interior, (0, math.log(xm/x0)), [1.+0j, g0], method="DOP853",
                    rtol=tol, atol=.05*tol)

    def exterior(t, state):
        x = xm+1j*(ray-t)
        r, dr = state
        det = x*(x+2*eps)
        k = eps*q+omega*(2*rp+x)*x
        pot = (k*k-2j*S*(x+eps)*k)/det+4j*S*omega*(rp+x)-lam
        ddr = -(2*(S+1)*(x+eps)*dr+pot*r)/det
        return [-1j*dr, -1j*ddr]

    rmax = rp+xm+1j*ray
    deriv = 1j*omega+(2j*omega-2*S-1)/rmax
    outs = solve_ivp(exterior, (0, ray), [1.+0j, deriv], method="DOP853",
                     rtol=tol, atol=.05*tol)
    if not ins.success or not outs.success:
        raise ArithmeticError("Teukolsky integration failed")
    f, fu = ins.y[:, -1]
    h, hx = outs.y[:, -1]
    return fu/f-xm*hx/h


def compute_deep(extended_check=False):
    l = m = 2
    delta = float(np.sqrt(7*m*m/4-(S+.5)**2-angular_value(l, m, m/2).real))
    # overlap with the primary grid followed by deeper eps, varied logarithmic phase
    eps_main = math.sqrt((1-.99999)*(1+.99999))
    seeds = np.unique(np.r_[eps_main, np.geomspace(.012, 1e-6, 24),
                             [1e-7, 1e-8, 1e-9, 1e-10]])[::-1]
    if extended_check:
        seeds = [eps_main, .0005, 1e-6, 1e-9]
    filename = "deep_shooting_check.csv" if extended_check else "deep_22.csv"
    with (DATA/filename).open("w", newline="") as out:
        w = csv.writer(out)
        w.writerow("eps n nu_re nu_im match_nu_re match_nu_im linear_eta_re linear_eta_im residual".split())
        for eps in seeds:
            for n in range(4):
                approx, eta = matched_nu(eps, m, delta, n)
                settings = {"tol": 7e-13, "ray": 52., "xm": .74} if extended_check else {}
                fun = lambda x: shooting_residual(l, m, eps, x, **settings)
                nu = complex_root(fun, approx, 2e-7)
                residual = abs(fun(nu))
                w.writerow([eps, n, nu.real, nu.imag, approx.real, approx.imag,
                            eta.real, eta.imag, residual])
                out.flush()
            print(f"{eps:.6g}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    compute_deep(parser.parse_args().check)
