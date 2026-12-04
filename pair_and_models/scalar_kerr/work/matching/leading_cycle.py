"""Leading two-branch near/far match for the scalar Kerr cubic.

M=1, positive m, Fourier phase exp(-i omega t+i m phi), A0 at null
infinity and unit bilinear spheroidal normalization at synchrony. Run this
file to regenerate the cycle. Both endpoint series use argument <= 1/2.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import special as sp
from scipy.linalg import eigh

DATA = Path(__file__).resolve().parents[2] / "data"


def angular_constants(m):
    ell = np.arange(m, m + 28)
    k = ell[1:]
    entries = np.sqrt((k**2 - m**2) / (4 * k**2 - 1))
    x = np.diag(entries, 1) + np.diag(entries, -1)
    eigenvalues, vectors = eigh(np.diag(ell * (ell + 1)) - (m / 2)**2 * (x @ x))
    mu, weights = sp.roots_legendre(90)
    factors = np.exp((sp.gammaln(ell-m+1) - sp.gammaln(ell+m+1)) / 2)
    basis = (np.sqrt((2*ell+1)/2)*factors)[:, None] * sp.lpmv(m, ell[:, None], mu)
    angular = vectors[:, 0] @ basis
    q0 = 3 / (2*np.pi) * (weights @ angular**4)
    q = 3 / (2*np.pi) * (weights @ (angular**4 * (1+mu**2)))
    return eigenvalues[0], q0, q


def gauss_series(a, b, c, order):
    j = np.arange(order, dtype=float)
    return np.r_[1.0, np.cumprod((j+a) * (j+b) / ((j+c) * (j+1)))]


def binomial_series(power, order):
    j = np.arange(order, dtype=float)
    return np.r_[1.0, np.cumprod((j-power) / (j+1))]


def product(*factors):
    out = factors[0]
    length = len(out)
    for other in factors[1:]:
        out = np.convolve(out, other)[:length]
    return out


def branch_product(factors):
    out = {0: np.ones(1)}
    for factor in factors:
        length = len(next(iter(factor.values())))
        next_out = {}
        for n, a in out.items():
            for k, b in factor.items():
                term = np.convolve(a, b)[:length]
                next_out[n+k] = next_out.get(n+k, 0) + term
        out = next_out
    return out


def term_integral(series, exponent):
    """Continued integral from 0 to 1/2 of t**(exponent-1) times the series."""
    p = exponent + np.arange(len(series))
    return series @ (np.exp2(-p) / p)


@dataclass
class MatchedScalar:
    m: int = 2
    order: int = 58

    def __post_init__(self):
        m = self.m
        eigenvalue, self.q0, self.qsigma = angular_constants(m)
        self.delta = np.sqrt(7*m**2/4 - 0.25 - eigenvalue)
        self.h = 0.5 + 1j*self.delta
        h = self.h
        self.D = 2*h - 1
        self.a, self.b = h-1j*m, 1-h-1j*m
        # Normalize W_(i m,i delta)(-i m x)/x at scri to exp[i m(r+2 log r)/2]/r.
        far_norm = np.exp(1j*m/2 - 1j*m*np.log(-1j*m))
        self.fplus = far_norm * (-1j*m)**h * sp.gamma(-self.D)/sp.gamma(self.b)
        self.fminus = far_norm * (-1j*m)**(1-h) * sp.gamma(self.D)/sp.gamma(self.a)

    def near_coeff(self, c):
        plus = sp.gamma(c)*sp.gamma(self.D)*sp.rgamma(self.a)*sp.rgamma(c-self.b)
        minus = sp.gamma(c)*sp.gamma(-self.D)*sp.rgamma(self.b)*sp.rgamma(c-self.a)
        return plus, minus

    def pole_c(self, n, reflection):
        """Newton root near c=a-n, using the analytic zero of reciprocal Gamma."""
        base = self.a - n
        plus, _ = self.near_coeff(base)
        slope = sp.gamma(base)*sp.gamma(-self.D)*sp.rgamma(self.b)*(-1)**n*sp.factorial(n)
        c = base + reflection*plus/slope
        for _ in range(12):
            plus, minus = self.near_coeff(c)
            diff_plus = plus * (sp.digamma(c) - sp.digamma(c-self.b))
            diff_minus = minus * (sp.digamma(c) - sp.digamma(c-self.a))
            correction = (reflection*plus-minus)/(reflection*diff_plus-diff_minus)
            c -= correction
            if abs(correction) < 3e-15:
                return c
        raise ArithmeticError("Matched root did not converge")

    def frobenius(self, c):
        """Reduced P(c,u) at u=0 and its two branches at u=1."""
        k = self.order
        plus, minus = self.near_coeff(c)
        left = gauss_series(c-self.a, self.b, c, k)
        right = {0: plus * gauss_series(c-self.a, self.b, 1-self.D, k),
                 1: minus * gauss_series(self.a, c-self.b, 1+self.D, k)}
        return left, right

    def overlap(self, target, c0):
        """Frozen scalar numerator and divided-difference derivative numerator."""
        h, k = self.h, self.order
        left_t, right_t = self.frobenius(target)
        left0, right0 = self.frobenius(c0)
        left_prod = product(left0, left0, left0.conj())
        right_prod = branch_product([right0, right0, {-j:v.conj() for j,v in right0.items()}])
        left_value = product(left_t, left_prod, binomial_series(1-2*h, k))
        scalar = term_integral(left_value, target)
        j = np.arange(k+1)
        deriv_prod = (self.m+1j*(2-h)+1j*j) * left_prod
        deriv_prod[:-1] -= 1j*j[1:]*left_prod[1:]
        left_d = product(left_t, deriv_prod, binomial_series(2-2*h, k))
        derivative = term_integral(left_d[:-1], target)
        right_d = {s:(self.m+1j*(2-h+s*self.D+j))*v for s,v in right_prod.items()}
        for is_derivative, branches in [(False, right_prod), (True, right_d)]:
            for s, coeff in branch_product([right_t, branches]).items():
                series = product(coeff, binomial_series(target-1, k))
                exponent = 2-2*h + s*self.D + int(is_derivative)
                val = term_integral(series, exponent)
                if is_derivative:
                    derivative += val
                else:
                    scalar += val
        return scalar, derivative

    def calculate(self, log_d):
        """log_d=log(2 epsilon). All observables returned are leading in epsilon."""
        q = (self.fminus/self.fplus)*np.exp(-self.D*log_d)
        c0, c1 = (self.pole_c(n, q) for n in (0, 1))
        nu0, nu1 = 1j*(c0-1), 1j*(c1-1)
        nuc = 2*nu0 - nu0.conjugate()
        cc = 1-1j*nuc
        p0, _ = self.near_coeff(c0)
        p1, n1 = self.near_coeff(c1)
        ddnu = -1j*(q*p1*(sp.digamma(c1)-sp.digamma(c1-self.b))
                     - n1*(sp.digamma(c1)-sp.digamma(c1-self.a)))
        p_c, n_c = self.near_coeff(cc)
        prefactor = abs(self.fplus)**2/(4*(1-2*self.h)*p0*abs(p0)**2)
        i1, j1 = self.overlap(c1, c0)
        ic, _ = self.overlap(cc, c0)
        kr = prefactor*self.qsigma*i1/ddnu
        d_z = prefactor*self.qsigma*ic*(nuc-nu1)/(q*p_c-n_c)
        kr_d = prefactor*self.q0/6*(nuc-nu1)*j1/ddnu
        return {"nu0":nu0, "nu1":nu1, "delta_nu":nuc-nu1, "I":i1, "J_der":j1,
                "Kres":kr, "physical_delta_z":d_z, "derivative_frozen_Kres":kr_d}


def csv_row(phase, log_d, result):
    row = {"phase_minus_2delta_log_d":phase, "log_2epsilon":log_d, "epsilon":np.exp(log_d)/2}
    for name, val in result.items():
        row[name+"_re"] = val.real
        row[name+"_im"] = val.imag
        row[name+"_abs"] = abs(val)
    row["epsilon_pole_over_gamma1"] = 2*abs(result["Kres"])/(-result["nu1"].imag)
    row["epsilon_physical_over_gamma1"] = 2*abs(result["physical_delta_z"])/(-result["nu1"].imag)
    return row


def save(filename, rows):
    with (DATA / filename).open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=2)
    parser.add_argument("--phases", type=int, default=180)
    args = parser.parse_args()
    m = args.m
    cal = MatchedScalar(m)
    prefix = f"matched_l{m}m{m}"
    phases = np.linspace(0, 2*np.pi, args.phases, endpoint=False)
    rows = [csv_row(t, -t/(2*cal.delta), cal.calculate(-t/(2*cal.delta))) for t in phases]
    save(prefix+"_cycle.csv", rows)
    # Each d in the cycle is representative up to exp[-j*pi/delta].
    spins = [0.9,0.95,0.97,0.98,0.99,0.995,0.997,0.999,0.9995,0.9999,0.99999,0.999999,
             0.9999999,0.99999999,0.999999999,0.9999999999]
    epsilons = [(v,np.sqrt((1-v)*(1+v))) for v in spins]
    epsilons.extend([(None,v) for v in [0.05,0.03,0.02,0.01,0.006,0.003,0.001,3e-4,1e-4,
                                         3e-5,1e-5,3e-6,1e-6,1e-7,1e-8,1e-10]])
    comparison = []
    for spin, eps in epsilons:
        log_d = np.log(2*eps)
        comparison.append({"chi":spin, **csv_row((-2*cal.delta*log_d)%(2*np.pi),log_d,
                                                 cal.calculate(log_d))})
    save(prefix+"_comparison.csv", comparison)
    print(f"delta {cal.delta:.13f}; |f-/f+| {abs(cal.fminus/cal.fplus):.10g}; "
          f"Qsigma {cal.qsigma:.12g}; Q0 {cal.q0:.12g}; |f+| {abs(cal.fplus):.12g}")
    for name in ("I_abs","Kres_abs","physical_delta_z_abs","derivative_frozen_Kres_abs",
                 "epsilon_pole_over_gamma1","epsilon_physical_over_gamma1","delta_nu_abs"):
        vals = [r[name] for r in rows]
        print(f"{name} {min(vals):.12g} .. {max(vals):.12g}")


if __name__ == "__main__":
    main()

