'Test a single spin -2 Kerr angular eigenfunction against KY Table I.'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import re
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import BarycentricInterpolator
from scipy.linalg import eig
from scipy.special import eval_jacobi, roots_jacobi

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
CONTINUED_FRACTIONS_DIR = (_RELEASE_ROOT / 'spectrum/continued_fractions')
sys.path.insert(0, str(CONTINUED_FRACTIONS_DIR / "work" / "solver"))
sys.path.insert(0, str(CONTINUED_FRACTIONS_DIR / "work" / "branches"))
from leaver import solve, angular_residual
from angular_check import operators


CHI = 0.692085
CHANNELS = ["00c0", "00c1", "01c0", "01c1", "11c0", "11c1"]
SCHWARZSCHILD_SEEDS = [
    .373671684-.088962316j, .346710997-.273914876j, .301053455-.478276983j,
    .251504962-.705148202j, .207514580-.946844890j,
]


def target_modes():
    """Follow the positive-frequency Schwarzschild roots in spin steps <= 0.025."""
    modes = []
    errors = []
    for n, seed in enumerate(SCHWARZSCHILD_SEEDS):
        w, A = solve(2, 2, n, 0., seed, 4., N=1800)
        assert abs(w-seed) < 2.e-8 and abs(A-4) < 1.e-13
        for spin in np.r_[np.arange(.025, CHI, .025), CHI]:
            next_w, next_A = solve(2, 2, n, spin, w, A, N=1800)
            assert abs(next_w-w) < .05
            w, A = next_w, next_A
        deep_w, deep_A = solve(2, 2, n, CHI, w + (1.e-5+7.e-6j), A + 2.e-5j,
                                rinv=n+1, N=3600)
        errors.append(max(abs(w-deep_w), abs(A-deep_A)))
        modes.append((deep_w, deep_A))
    assert max(errors) < 2.e-10
    return modes, max(errors)


def angular_ratios(c, ell_max=18):
    """Right eigenvector of the Berti--Klein angular operator."""
    diagonal, x, x2 = operators(2, ell_max)
    values, vectors = eig(diagonal - 4*c*x - c*c*x2)
    idx = np.argmin(values.real)
    v = vectors[:,idx]
    return values[idx], v[1:3]/v[0]


def collocation_ratios(c, degree=24):
    """Check using the regular angular ODE and Jacobi quadrature of S=(1+x)^2 f."""
    j = np.arange(degree+1)
    x = np.cos(j*np.pi/degree)
    weights = (-1.)**j
    weights[[0,-1]] *= .5
    difference = x[:,None]-x[None,:]
    np.fill_diagonal(difference, 1.)
    diff = (weights[None,:]/weights[:,None])/difference
    np.fill_diagonal(diff, 0.)
    np.fill_diagonal(diff, -diff.sum(axis=1))
    H = (-(1-x*x)[:,None]*(diff@diff) - (4-6*x)[:,None]*diff
         + np.diag(4-4*c*x-c*c*x*x))
    vals, vecs = eig(H)
    f = vecs[:,np.argmin(vals.real)]
    nodes, quad_weights = roots_jacobi(degree+3, 0, 4)
    f_points = BarycentricInterpolator(x, f, wi=weights)(nodes)
    signal = quad_weights*f_points
    return np.array([np.sqrt((2*ell+1)/5)*np.sum(signal*eval_jacobi(ell-2,0,4,nodes))/sum(signal)
                     for ell in (3,4)])


def table_values():
    rows = []
    for line in (ROOT/"inputs_ky.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("| I"):
            values = re.findall(r"([-+]?\d+\.\d+)\s*([+-])\s*(\d+\.\d+)\s*i", line)
            assert len(values) == 3
            rows.append([complex(float(r),float(sign+im)) for r,sign,im in values])
    assert len(rows) == len(CHANNELS)
    return dict(zip(CHANNELS,rows))


def separate_result(row, key, z):
    row[key+"_re"] = z.real
    row[key+"_im"] = z.imag


def run():
    modes, root_error = target_modes()
    z = table_values()
    rows = []
    for channel in CHANNELS:
        a,b,k = [int(channel[i]) for i in (0,1,3)]
        nt = a+b+k+1
        target, separation = modes[nt]
        source = modes[a][0]+modes[b][0]-modes[k][0].conjugate()
        ratios = {}
        checks = []
        for key, freq in (("target",target),("source",source),
                          ("argflip_target",-target),("argflip_source",-source)):
            c = CHI*freq
            A, v = angular_ratios(c)
            _, short = angular_ratios(c, 10)
            _, long = angular_ratios(c, 28)
            if key == "target":
                assert abs(A-separation) < 1.e-12
            assert abs(angular_residual(c, A, 2, 0)) < 1.e-11
            checks.append([max(abs(v-short)),max(abs(v-long)),
                           max(abs(v-collocation_ratios(c)))])
            ratios[key] = v
        check = np.max(checks,axis=0)
        assert max(check) < 2.e-11
        observed = np.array(z[channel][1:])/z[channel][0]
        observed_vector = np.r_[1,observed]
        pole_vector = np.r_[1,ratios["target"]]
        best_amp = np.vdot(pole_vector,observed_vector)/np.vdot(pole_vector,pole_vector)
        orth_fraction = np.linalg.norm(observed_vector-best_amp*pole_vector)/np.linalg.norm(observed_vector)
        for index, ell in enumerate([3,4]):
            R = observed[index]
            row = {"channel":channel, "chi":CHI, "n_target":nt, "ell":ell}
            separate_result(row,"omega_target",target)
            separate_result(row,"omega_source",source)
            separate_result(row,"z22",z[channel][0])
            separate_result(row,"z_l2",z[channel][index+1])
            separate_result(row,"table_ratio",R)
            # Six printed decimal places in both real and imaginary components.
            eps = np.sqrt(2.)*.5e-6
            row["table_ratio_abs_rounding_bound"] = eps*(1+abs(R))/(abs(z[channel][0])-eps)
            for key,v in ratios.items():
                pred = v[index]
                separate_result(row,key,pred)
                row[key+"_abs_error"] = abs(pred-R)
                row[key+"_rel_error"] = abs(pred-R)/abs(R)
            separate_result(row,"z_minus_target_ratio_z22",z[channel][index+1]-ratios["target"][index]*z[channel][0])
            row["source_target_abs_change"] = abs(ratios["source"][index]-ratios["target"][index])
            row["orthogonal_fraction_l234"] = orth_fraction
            row["max_l10_l18"] = check[0]
            row["max_l18_l28"] = check[1]
            row["max_collocation_difference"] = check[2]
            rows.append(row)
    assert len(rows) == 12
    with (ROOT/"data"/"ky_angular_test.csv").open("w",newline="",encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    def zfmt(z):
        return f"{z.real:.5f}{z.imag:+.5f}i"
    print("M_f * omega from n=0 to 4", [zfmt(z) for z,_ in modes])
    print("Max doubled-depth / changed-inversion frequency or eigenvalue change", root_error)
    for r in rows:
        def get(key):
            return complex(r[key+"_re"], r[key+"_im"])
        print(r["channel"], r["ell"], zfmt(get("table_ratio")), zfmt(get("target")),
              zfmt(get("source")), f"{100*r['target_rel_error']:.2f}%",
              f"{100*r['orthogonal_fraction_l234']:.2f}%", f"{r['table_ratio_abs_rounding_bound']:.2g}")
    print("Maximum change with L=10,28, coordinate collocation",
          [max(r[key] for r in rows) for key in ("max_l10_l18","max_l18_l28","max_collocation_difference")])


if __name__ == "__main__":
    run()
