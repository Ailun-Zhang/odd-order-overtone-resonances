'Kerr 220/221 poles in units of final M and their extremality derivatives.'
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import argparse
import csv
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from mpmath import mp
from scipy.linalg.lapack import zgtsv
from scipy.optimize import root

ROOT = Path(__file__).resolve().parents[1]
ZDM = (_RELEASE_ROOT / 'spectrum/ladder') / 'work' / 'zdm'
sys.path.insert(0, str(ZDM))
from matched import shifts
from ringdown import angular_eigenvalue

GRID = (0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.003, 0.002,
        0.001, 0.0005, 0.0003, 0.0002, 0.0001)
DELTA = mp.mpf('2.0509289661779879246740239')  # Also evaluated from A at synchrony.


def radial_cf(tau, eps, chi, ang, overtone, depth):
    """ladder inverted Leaver recurrence in tau=(2 M omega-2 chi)/epsilon."""
    # xi,eta are evaluated before subtracting two O(1/epsilon) terms.
    s = -2
    omega = chi + 0.5 * eps * tau
    xi = -s - 0.5j * (tau + 2 * omega)
    eta = -0.5j * (tau - 2 * omega)
    p = 1j * omega * eps
    alpha = 1 + 2*s + xi + eta - 2j*omega
    gamma, delta = 1+s+2*eta, 1+s+2*xi
    mean = (gamma+delta)/2
    sigma = (ang + (chi**2-8)*omega**2 + p*(2*alpha+gamma-delta)
             + (1+s-mean)*(s+mean))
    db = 4*p - 2*alpha + gamma - delta
    b0 = alpha*(4*p-delta)-sigma
    # The finite continued fraction is the Schur complement of this
    # tridiagonal tail. LAPACK evaluates it without a Python loop of depth N.
    j = np.arange(overtone+1, depth+1, dtype='d')
    center = j*(-2*j+db)+b0
    upper = (j+1)*(j+delta)
    lower = (j+alpha-1)*(j+alpha-gamma)
    center[-1] += upper[-1]  # c_(N+1)/c_N=1, as in the ladder recurrence.
    rhs = np.zeros((len(j),1), dtype='D')
    rhs[0,0] = -lower[0]
    _, _, _, sol, info = zgtsv(lower[1:], center, upper[:-1], rhs,
                                overwrite_dl=1, overwrite_d=1, overwrite_du=1, overwrite_b=1)
    if info:
        raise ArithmeticError(('tridiagonal tail', info))
    ratio = sol[0,0]
    left = 0j
    for j in range(overtone):
        left = -(j+1)*(j+delta)/(j*(-2*j+db)+b0+(j+alpha-1)*(j+alpha-gamma)*left)
    j = overtone
    return (j*(-2*j+db)+b0 + (j+alpha-1)*(j+alpha-gamma)*left
            + (j+1)*(j+delta)*ratio)


def pole_tau(eps, overtone, seed, depth, angular_size):
    chi = np.sqrt((1-eps)*(1+eps))
    def residual(point):
        tau = complex(*point)
        omega = chi + 0.5*eps*tau
        ang = angular_eigenvalue(2, chi*omega, angular_size)
        val = radial_cf(tau, eps, chi, ang, overtone, depth)
        return val.real, val.imag
    fit = root(residual, (seed.real, seed.imag), tol=8e-13)
    if max(abs(np.array(residual(fit.x)))) > 2e-11:
        raise ArithmeticError((eps, overtone, fit.x, fit.message, residual(fit.x)))
    return complex(*fit.x)


def derivative(eps, chi, tau, overtone, depth):
    def centered(fraction):
        h = fraction*eps
        hi = pole_tau(eps+h, overtone, tau, depth, 20)
        lo = pole_tau(eps-h, overtone, tau, depth, 20)
        return (hi-lo)/(2*h)
    coarse = centered(.001)
    fine = centered(.0005)
    dtau = (4*fine-coarse)/3
    return -eps/chi + 0.5*(tau+eps*dtau), abs(eps*(fine-coarse))/6


def compute(eps):
    chi = np.sqrt((1-eps)*(1+eps))
    kappa = eps/(2*(1+eps))
    omega_h = chi/(2*(1+eps))
    depth1 = max(440, int(np.ceil(36/eps)))
    depth2 = max(950, int(np.ceil(85/eps)))
    result = dict(epsilon=eps, chi=chi, kappa=kappa, omega_h=omega_h)
    taus = []
    errors, derivative_errors = [], []
    for n in (0,1):
        seed_omega = 2*omega_h+kappa*(2-float(DELTA)-1j*(n+.5))
        seed_tau = 2*(seed_omega-chi)/eps
        coarse = pole_tau(eps, n, seed_tau, depth1, 14)
        tau = pole_tau(eps, n, coarse, depth2, 20)
        taus.append(tau)
        omega = chi + eps*tau/2
        dw, err = derivative(eps, chi, tau, n, depth2)
        derivative_errors.append(err)
        errors.append(eps*abs(tau-coarse)/2)
        result.update({f'w{n}_re':omega.real, f'w{n}_im':omega.imag,
                       f'dw{n}_de_re':dw.real, f'dw{n}_de_im':dw.imag,
                       f'dw{n}_dchi_re':-chi/eps*dw.real, f'dw{n}_dchi_im':-chi/eps*dw.imag})
        if n == 0:
            ang = angular_eigenvalue(2, chi*omega, 20)
            result.update(angular0_re=ang.real, angular0_im=ang.imag)
    if not 2.85 < taus[1].imag/taus[0].imag < 3.15:
        raise ArithmeticError(('branch', eps, taus))
    detuning = eps*(2*taus[0]-taus[0].conjugate()-taus[1])/2
    result.update(detuning_re=detuning.real, detuning_im=detuning.imag,
                  detuning_abs_over_gamma1=abs(detuning)/-result['w1_im'],
                  pole_depth_coarse=depth1, pole_depth_fine=depth2,
                  max_depth_change=max(errors), max_derivative_extrapolation=max(derivative_errors))
    with mp.workdps(42):
        e = mp.mpf(str(eps))
        delta = mp.mpf('2.0509289661779879246740239')
        first, full = shifts(mp.sqrt(1-e*e), delta)
        b0 = first[0]
        # Coefficients of x^(-1/2-s+/-i delta) in the outgoing far solution.
        # Kummer asymptotics use Gamma(b-a) with b-a=1/2+s+i delta-i m.
        def reflected_ratio(s):
            return mp.exp(-mp.pi*delta)*abs(mp.gamma(mp.mpf('.5')+s-1j*(2+delta))
                                             / mp.gamma(mp.mpf('.5')+s-1j*(2-delta)))
        scaled_gap = 2*full[0]-mp.conj(full[0])-full[1]
        result.update(matched_b0_first_re=float(b0.real), matched_b0_first_im=float(b0.imag),
                      matched_b0_first_abs=float(abs(b0)),
                      matched_radial_reflection_sminus2_abs=float(reflected_ratio(-2)),
                      matched_radial_reflection_splus2_abs=float(reflected_ratio(2)),
                      matched_detuning_abs_over_leading_width=float(abs(scaled_gap)/(mp.mpf('1.5')-full[1].imag)))
    return result


def write_spectrum():
    rows = [compute(eps) for eps in GRID]
    with (ROOT/'data'/'spectrum.csv').open('w', newline='', encoding='utf8') as out:
        writer = csv.DictWriter(out, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def check_mst(rows):
    from leaver_mp import angular
    from mst_check import solve
    with mp.workdps(36):
        delta = mp.sqrt(mp.mpf('4.75')-angular(mp.mpf(1)).real)
        assert abs(delta-mp.mpf('2.0509289661779879246740239')) < mp.mpf('1e-24')
    with (ROOT/'data'/'spectrum_mst_check.csv').open('w', newline='', encoding='utf8') as out:
        writer = csv.writer(out)
        writer.writerow(('epsilon','n','mst_w_re','mst_w_im','abs_difference_from_Leaver','MST_depth_change'))
        for row in rows:
            if row['epsilon'] not in (.1, .01, .001, .0001):
                continue
            for n in (0,1):
                with mp.workdps(46):
                    e = mp.mpf(str(row['epsilon']))
                    x = e**2/(1+mp.sqrt(1-e*e))
                    lo, state = solve(x, n, 2, 10, 32)
                    freq, _ = solve(x, n, 2, 17, 44, state)
                    leaver = mp.mpc(row[f'w{n}_re'],row[f'w{n}_im'])
                    diff = abs(freq-leaver)
                    assert diff < mp.mpf('3e-13') and abs(lo-freq)<mp.mpf('1e-18')
                    writer.writerow((str(e), n, mp.nstr(freq.real,24), mp.nstr(freq.imag,24),
                                     mp.nstr(diff,8), mp.nstr(abs(lo-freq),8)))
                    out.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-mst', action='store_true')
    cmd = parser.parse_args()
    rows = write_spectrum()
    if cmd.check_mst:
        check_mst(rows)
