'Single-helicity Kerr 220 fluxes for unit L2-normalized asymptotic strain.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[3]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
from scipy.linalg import eig
from scipy.special import binom, gamma as gamma_fn


ROOT = Path(__file__).resolve().parents[1]
M_AZ = 2
sys.path.insert(0, str((_RELEASE_ROOT / 'spectrum/ladder') / 'work' / 'zdm'))
from ringdown import angular_basis


def minimal_sum(depth, delta, alpha, gamma, b_linear, b_constant):
    """Miller recursion plus nested summation of the minimal Leaver series at 1."""
    ratio = 0j
    series = 1 + 0j
    delta, alpha, gamma, b_linear, b_constant = map(
        complex, (delta, alpha, gamma, b_linear, b_constant))
    for n in range(depth, 0, -1):
        upper = (n + 1) * (n + delta)
        center = n * (-2 * n + b_linear) + b_constant
        lower = (n + alpha - 1) * (n + alpha - gamma)
        ratio = -lower / (center + upper * ratio)
        series = 1 + ratio * series
    return series, b_constant + delta * ratio


def transmission(e, omega, angular_minus, s, depth):
    """Full R_s horizon coefficient / infinity coefficient on fixed u,v cuts."""
    a = np.sqrt((1 - e) * (1 + e))
    d = 2 * e
    xi = -s - 1j * (2 * (1 + e) * omega - M_AZ * a) / d
    eta = -1j * (2 * (1 - e) * omega - M_AZ * a) / d
    p = 1j * omega * e
    alpha = 1 + 2 * s + xi + eta - 2j * omega
    gamma, delta = 1 + s + 2 * eta, 1 + s + 2 * xi
    mean = (gamma + delta) / 2
    angular = angular_minus if s == -2 else angular_minus - 4
    sigma = (angular + (a*a - 8)*omega**2 + p*(2*alpha + gamma - delta)
             + (1 + s - mean)*(s + mean))
    b_linear = 4*p - 2*alpha + gamma - delta
    b_constant = alpha*(4*p - delta) - sigma
    series, recurrence_residual = minimal_sum(depth, delta, alpha, gamma,
                                              b_linear, b_constant)
    factor = np.exp(2j*omega*(1 + e) + (-1 + 4j*omega)*np.log(d))
    return factor / series, abs(recurrence_residual)


def angular_ts(a, omega, angular_minus):
    """BGL 2.22 expressed in the spin -2 radial separation constant lambda."""
    c = a * omega
    lam = angular_minus + c*c - 2*M_AZ*c
    return (lam**2 * (lam + 2)**2 + 8*c*(M_AZ-c)*lam*(5*lam + 6)
            + 48*c**2*(2*lam + 3*(M_AZ-c)**2))


def angular_norm_check(c, angular_minus, expected_constant):
    """Independently recover the angular TS factor from polar endpoint weights."""
    spherical, x, xx = angular_basis(M_AZ, 18)
    eigenvalues, modes = eig(spherical - 4*c*x - c*c*xx)
    selected = modes[:, np.argmin(abs(eigenvalues - angular_minus))]
    ell = np.arange(2, len(selected)+2)
    legendre = selected*np.sqrt(2*ell+1)
    # Spin -2, m=2, spherical harmonic is proportional to
    # (1+x)^2 P_(ell-2)^(0,4)(x). These are south-to-north polar coefficients.
    angular_ratio = sum(legendre*(-1)**(ell-2)*binom(ell+2, 4))/sum(legendre)
    return abs((24*angular_ratio)**2/expected_constant - 1)


def matched(first_shift, overtone=0):
    """Whittaker-to-Gauss matching, input the first-order fundamental shift."""
    delta = 2.05092896617799
    p = 0.5 - 1j*delta
    s, m = 2, M_AZ
    pole = 2j*delta - overtone
    shift = first_shift
    for n in range(1, overtone+1):
        shift *= (n-2j*delta)/n
    z0 = -1j*shift
    z = z0
    for _ in range(4):
        polynomial = np.prod([1-z/n for n in range(1, overtone+1)])
        z = z0*gamma_fn(1+z)*gamma_fn(pole)/(gamma_fn(z+pole)*polynomial)
    nu = m - 1j*(p+overtone) + 1j*z
    far_plus = (np.exp(1j*m/2)*(-1j*m)**(s - 1j*m + 0.5 + 1j*delta)
                * gamma_fn(-2j*delta)/gamma_fn(0.5+s-1j*m-1j*delta))
    near_plus = (gamma_fn(1-s-1j*nu)*gamma_fn(1-2*p)
                 / (gamma_fn(1-s-p-1j*m)*gamma_fn(1-p+1j*(m-nu))))
    tplus_scaled = abs(far_plus/near_plus)
    angular = angular_ts(1, 1, 4.75-delta**2)
    h2_scaled = tplus_scaled**2*(abs(angular) + 144)/(64*np.pi*abs(nu)**2*abs(1+1j*nu)**2)
    return dict(matched_Tplus_abs_over_2eps_3half=tplus_scaled,
                matched_eps_H2_over_A2=h2_scaled,
                matched_E_H_over_E_inf=2*np.pi*h2_scaled*nu.real)


def charges(e, w, angular_minus, depth_scale=280):
    a = np.sqrt((1 - e) * (1 + e))
    rp = 1 + e
    b = 2*rp
    horizon_area = 4*np.pi*b
    kappa = e/b
    omega_h = a/b
    kr, gamma = w.real - M_AZ*omega_h, -w.imag
    k = complex(kr, -gamma)
    depth = max(600, int(np.ceil(depth_scale/e)))
    coarse, _ = transmission(e, w, angular_minus, 2, depth//2)
    tplus, res_plus = transmission(e, w, angular_minus, 2, depth)
    tminus, res_minus = transmission(e, w, angular_minus, -2, depth)
    d = 2*e
    k4 = 2*b*k
    horizon_gamma = (k4 + 2j*d)*(k4 + 1j*d)*k4*(k4 - 1j*d)
    angular_constant = angular_ts(a, w, angular_minus)
    radial_constant = angular_constant + (12*w)**2
    # BGL 2.38b, applied at both endpoints for a horizon-normalized ingoing mode.
    ts_relative = abs(tminus * horizon_gamma/radial_constant * (16*w**4)/tplus - 1)
    weyl2 = (abs(tplus)**2*(abs(angular_constant) + 144*abs(w)**2)
             /(1024*b**4*abs(w)**4))
    horizon_strain2 = 2*weyl2/(np.pi*abs(k)**2*abs(kappa + 1j*k)**2)
    prefactor = horizon_area * horizon_strain2 / (32*np.pi)
    gen = prefactor*abs(k)**2
    ang_h = prefactor*M_AZ*kr
    energy_h = omega_h*ang_h + gen
    energy_cut = omega_h*ang_h + kappa/(kappa + 2*gamma)*gen
    area_rate = 8*np.pi*gen/(kappa + 2*gamma)
    energy_inf = abs(w)**2/(16*np.pi)
    ang_inf = M_AZ*w.real/(16*np.pi)
    dmass = energy_cut/(2*gamma)
    dj = ang_h/(2*gamma)
    da_frac = area_rate/(2*gamma*horizon_area)
    dj_frac = dj/a
    de = (1 - e**2)*(da_frac - dj_frac)
    dk_frac = de/(e*(1 + e)) - dmass
    domega = omega_h*(dj_frac - da_frac - dmass)
    return dict(epsilon=e, chi=a, omega_re=w.real, omega_im=w.imag, kappa=kappa,
                omega_h=omega_h, k_re=kr, gamma=gamma, T_plus_re=tplus.real,
                T_plus_im=tplus.imag, T_minus_re=tminus.real, T_minus_im=tminus.imag,
                psi0_HH_norm2=weyl2, H2_over_A2=horizon_strain2,
                flux_E_inf=energy_inf, flux_J_inf=ang_inf, flux_gen_H=gen,
                flux_E_H_canonical=energy_h, flux_E_H_cut=energy_cut,
                flux_J_H=ang_h, area_rate_H=area_rate,
                E_H_canonical_over_E_inf=energy_h/energy_inf,
                E_H_cut_over_E_inf=energy_cut/energy_inf, J_H_over_J_inf=ang_h/ang_inf,
                tail_E_inf=energy_inf/(2*gamma), tail_J_inf=ang_inf/(2*gamma),
                tail_E_H_canonical=energy_h/(2*gamma), tail_M_H_cut=dmass,
                tail_J_H=dj, tail_area_H_fraction=da_frac, tail_epsilon_H_cut=de,
                tail_kappa_H_cut_fraction=dk_frac, tail_Omega_H_cut=domega,
                leaver_depth=depth, T_plus_relative_refinement=abs(coarse/tplus - 1),
                radial_TS_relative_error=ts_relative, CF_residual_plus=res_plus,
                CF_residual_minus=res_minus,
                angular_TS_relative_error=angular_norm_check(a*w, angular_minus, angular_constant))


def main():
    data_dir = ROOT / 'data'
    with (data_dir / 'spectrum.csv').open(encoding='utf-8-sig', newline='') as fh:
        spectrum = list(csv.DictReader(fh))
    records = []
    for row in spectrum:
        e = float(row['epsilon'])
        w = complex(float(row['w0_re']), float(row['w0_im']))
        angular = complex(float(row['angular0_re']), float(row['angular0_im']))
        record = charges(e, w, angular)
        b = complex(float(row['matched_b0_first_re']), float(row['matched_b0_first_im']))
        record.update(matched(b))
        records.append(record)
    for row in records:
        assert row['radial_TS_relative_error'] < 2e-4, row
        assert row['T_plus_relative_refinement'] < 2e-5, row
        assert row['angular_TS_relative_error'] < 2e-11, row
        assert abs(row['flux_E_H_cut'] - row['omega_h']*row['flux_J_H']
                   - row['kappa']*row['area_rate_H']/(8*np.pi)) < 2e-16, row
    with (data_dir / 'fluxes.csv').open('w', newline='', encoding='utf-8') as fh:
        writer = csv.DictWriter(fh, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"{len(records)} rows; max TS residual {max(x['radial_TS_relative_error'] for x in records):.3g}; "
          f"max transfer refinement {max(x['T_plus_relative_refinement'] for x in records):.3g}")


if __name__ == '__main__':
    main()
