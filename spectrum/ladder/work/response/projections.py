"""One-pole response and unweighted complex-strain projections, in remnant units."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()


import csv
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial

from ringdown import angular_eigenvalue, frequency


DATA = Path(__file__).resolve().parents[2] / "data"
KY_SPIN = 0.692085


def fit_free_exponential(target, drive, target_amp=0j, tone_amp=0j, forcing=0j):
    """Global L2 one-exponential fit to B*u + C*v + N*(u-v)/d."""
    gamma = -target.imag
    # In the target's rotating frame s = (gamma_fit - i*f_offset) / gamma.
    q = -drive.imag / gamma + 1j * (drive.real - target.real) / gamma
    x = Polynomial([0, 1])
    den_h = (x+1)*(x+q)
    num_h = target_amp*(x+q)+tone_amp*(x+1)+forcing/gamma
    den = num_h*den_h.deriv()-num_h.deriv()*den_h
    n = num_h*den_h-x*den
    # The real objective is 2*Re[s] |H(s)|^2. At a nonzero stationary
    # solution Conjugate[s] = -H/H' - s = n(s)/den(s). Compose this with
    # its conjugate and reject roots that fail the original equation.
    def compose_conjugate(p):
        c0,c1,c2 = np.pad(p.coef,(0,3-len(p.coef))).conjugate()
        return c0*den**2 + c1*n*den + c2*n**2
    poly = compose_conjugate(n) - x*compose_conjugate(den)
    roots = [r for r in poly.roots()
             if r.real > 0 and abs(den(r))>0 and abs(r.conjugate()-n(r)/den(r))<1e-7]
    assert roots
    best = max(roots, key=lambda r: r.real*abs(num_h(r)/den_h(r))**2)
    g = gamma*best.real
    nu = target.real - gamma*best.imag
    inner = num_h(best)/(gamma*den_h(best))
    return g, nu, 2*g*inner, 2*g*abs(inner)**2


def projections(target, drive):
    k, kc = -2*target.imag, -2*drive.imag
    d = 1j*(drive - target)
    s = k + d
    w = d/s
    r = abs(w)
    r0_drive = np.sqrt(k / (k+kc))
    drive_norm_sq = (k+kc) / (k*kc*abs(s)**2)
    fit_g, fit_nu, fit_c, fit_norm_sq = fit_free_exponential(target, drive, forcing=1)
    residuals = {
        "tone_amp": r,
        "tone_amp_freq_tangent": r**2,
        "switched_amp": r0_drive,
        "switched_amp_freq_tangent": r0_drive*r,
        "switched_alone_free_exp": np.sqrt(1-fit_norm_sq/drive_norm_sq),
    }
    out = {"delta_re": (drive-target).real, "delta_im": (drive-target).imag,
           "abs_delta_over_gamma221": abs(d)/(-target.imag)}
    for label, value in residuals.items():
        out[label+"_resid_norm_frac"] = value
        out[label+"_absorbed_power_frac"] = 1-value**2
    biases = {"tone_fixed_B_per_C": k/s, "tone_free_B_per_C": 1-w**2,
              "tone_free_B_domega_per_C": -1j*k**2*d/s**2,
              "switched_fixed_B_per_N": 1/s, "switched_free_B_per_N": d/s**2,
              "switched_free_B_domega_per_N": 1j*k**2/s**2,
              "switched_alone_best_B_per_N": fit_c}
    for label, value in biases.items():
        out[label+"_re"] = value.real
        out[label+"_im"] = value.imag
    out["switched_alone_best_gamma_over_gamma221"] = fit_g/(-target.imag)
    out["switched_alone_best_real_freq"] = fit_nu
    return out


def main():
    samples = [0, .2, .4, .55, KY_SPIN, .7, .8, .85, .9, .93, .95, .97,
               .98, .985, .99, .993, .995, .997, .998, .9985, .999, .9993,
               .9995, .9997, .9998, .9999, .99995, .99998, .99999]
    modes = [.37367168442-.08896231569j, .34671099688-.27391487529j]
    delta = np.sqrt(7 - 2.25 - angular_eigenvalue(2, 1., 24).real)
    rows = []
    for spin in samples:
        eps = np.sqrt((1-spin)*(1+spin))
        kappa = eps/(2*(1+eps))
        for n in (0,1):
            seed = modes[n] if spin < .97 else 1-kappa*(delta+1j*(.5+n))
            depth = int(max(450, 20/kappa))
            coarse = frequency(spin, 2, n, seed, depth, 16)
            modes[n] = frequency(spin, 2, n, coarse, 2*depth, 22)
            assert abs(modes[n]-coarse) < 5e-10
        parent, target = modes
        drive = 2*parent - parent.conjugate()
        row = dict(chi=spin, omega220_re=parent.real, omega220_im=parent.imag,
                   omega221_re=target.real, omega221_im=target.imag)
        row.update(projections(target, drive))
        rows.append(row)
    with (DATA/"response_spin.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row['chi'] in {0, KY_SPIN, .7, .9, .99, .999, .9999, .99999}:
            print(row['chi'], *(f"{row[name]:.6g}" for name in [
                'abs_delta_over_gamma221','tone_amp_resid_norm_frac',
                'switched_amp_resid_norm_frac', 'switched_amp_freq_tangent_resid_norm_frac',
                'switched_alone_free_exp_resid_norm_frac']))


def calibrated_fit():
    with (DATA/"response_ky_calibration.csv").open() as f:
        cal = next(csv.DictReader(f))
    with (DATA/"response_spin.csv").open() as f:
        row = next(r for r in csv.DictReader(f) if float(r["chi"])==KY_SPIN)
    w0 = complex(float(row["omega220_re"]),float(row["omega220_im"]))
    w1 = complex(float(row["omega221_re"]),float(row["omega221_im"]))
    omega_c = 2*w0-w0.conjugate()
    q = (.233595+.065330j)*float(cal["A220"])**3/float(cal["A221"])*np.exp(
        -1j*float(cal["theta221_minus_theta220_rad"]))
    for label,background in [("outgoing",1.),("switched_pole_only",1.-q)]:
        g, nu, best, _ = fit_free_exponential(w1,omega_c,target_amp=background,tone_amp=q)
        fixed = background+q*(-2*w1.imag)/(-2*w1.imag+1j*(omega_c-w1))
        print(label, "fixed deltaB/B",fixed-1,"modulus",abs(fixed)-1,
              "global deltaB/B",best-1,"modulus",abs(best)-1,"delta Mf omega",nu-1j*g-w1)


if __name__ == "__main__":
    main()
    calibrated_fit()
