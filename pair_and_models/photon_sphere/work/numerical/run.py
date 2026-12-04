'Frozen-cubic scalar residues in scalar_kerr units. Run from the photon_sphere project with'

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
import math
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import mpmath as mp
import numpy as np
from balanced import BalancedSolver
from forced_leaver import ForcedLeaver
from kerr_scalar import Solver, angular, cf_root, get_poles
from precision_cf import root as mp_root

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT/"data"
ELLS = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512)
SPINS = (0.0, 0.7)


def cols(name, val):
    return {name+"_re": val.real, name+"_im": val.imag, name+"_abs": abs(val)}


def output(name, rows):
    file = DATA/("numeric_"+name+".csv")
    with file.with_suffix(".writing").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    file.with_suffix(".writing").replace(file)


def eq_seed(ell, a, n):
    r = 2*(1+np.cos(2*np.arccos(-a)/3))
    orbital = 1/(a+r**1.5)
    vertical = orbital*np.sqrt(1-4*a/r**1.5+3*a**2/r**2)
    instability = np.sqrt(3)*(r-1)/(r*(r+3))
    return ell*orbital+0.5*vertical-1j*(n+.5)*instability


def frequencies(ell, a):
    coarse = dict(digits=52, depth=max(380, 2*ell+120), angular_size=12)
    fine = dict(digits=82, depth=max(760, 3*ell+180), angular_size=20)
    returned, details = [], []
    for n in range(2):
        seed = get_poles(a, ell)[n] if ell in (2, 3) else eq_seed(ell, a, n)
        wc = mp_root(ell, a, n, seed, **coarse)
        wf = mp_root(ell, a, n, wc, **fine)
        with mp.workdps(82):
            diff = float(abs(wc-wf))
            pole = complex(wf)
            exact_re = mp.nstr(mp.re(wf), 32)
            exact_im = mp.nstr(mp.im(wf), 32)
        # Also check the original scalar_kerr continued fraction in double precision in
        # the range where its unshifted recurrence is well conditioned.
        diff64 = ""
        if ell <= 64:
            old = cf_root(a, ell, n, seed, depth=640 if ell<32 else 960)
            diff64 = abs(pole-old)
        if abs(pole-seed) >= 0.08 or not pole.imag < 0:
            raise RuntimeError(f"Unexpected pole branch {a}, {ell}, {n}")
        row = dict(chi=a, ell=ell, L=ell+.5, n=n, seed_re=seed.real, seed_im=seed.imag,
                   omega_re=exact_re, omega_im=exact_im, cf_refinement_abs=diff,
                   cf_binary64_diff_abs=diff64)
        row.update({"coarse_"+k: v for k,v in coarse.items()})
        row.update({"fine_"+k: v for k,v in fine.items()})
        returned.append(pole)
        details.append(row)
    if not returned[1].imag < 2.6*returned[0].imag:
        raise RuntimeError("Two distinct ladder members required")
    return np.array(returned), details


def circle(model, pole, spacing, *, fraction, count, drive=None, samples=False):
    radius = fraction*spacing
    center = pole+(.12+.07j)*radius
    q = radius*np.exp(2j*np.pi*(np.arange(count)+.31)/count)
    w = center+q
    y = np.asarray([model.z(wj) for wj in w])
    res = np.mean(q*y)
    center_difference = (center-pole)+np.mean(q**2*y)/res
    reg = None
    if drive is not None:
        if abs(drive-center) >= .85*radius:
            raise ArithmeticError("Physical point must lie inside the contour")
        reg = np.mean(q*y/(w-drive))
    return res, abs(center_difference), reg, (w, y) if samples else None


def evaluate(model, poles, fine=False):
    drive = 2*poles[0]-poles[0].conjugate()
    spacing = abs(poles[0]-poles[1])
    physical = model.z(drive)
    residues, diagnostics, samples = [], {}, []
    for n, pole in enumerate(poles):
        res, err, bg, scan = circle(model, pole, spacing, fraction=.24,
                                    count=48 if fine else 32, drive=drive if n==1 else None,
                                    samples=fine)
        diagnostics[f"pole{n}_spectral_minus_cf_abs"] = err
        if fine:
            alt, _, _, _ = circle(model, pole, spacing, fraction=.12, count=24)
            diagnostics[f"R{n}_circle_change_rel"] = abs(alt-res)/abs(res)
            for j,(w,y) in enumerate(zip(*scan)):
                samples.append(dict(n=n, j=j, omega_re=w.real, omega_im=w.imag,
                                    response_re=y.real,response_im=y.imag))
        residues.append(res)
    delta = drive-poles[1]
    split = residues[1]/delta
    observables = dict(R0=residues[0], R1=residues[1], ratio=residues[1]/residues[0],
                       Delta=delta, z_split=split, physical=physical, regular=bg)
    fraction = abs(split)/(abs(split)+abs(bg))
    diagnostics["physical_reconstruction_rel"] = abs(physical-(split+bg))/abs(physical)
    diagnostics["fraction_from_direct_difference_abs"] = abs(fraction-abs(split)/(abs(split)+abs(physical-split)))
    return observables, fraction, diagnostics, samples


def solve(ell, a, poles):
    L = ell+.5
    cases = [
        ("leaver_x_coarse", Solver, max(64,math.ceil(.9*ell+40)), 9),
        ("leaver_x_medium", Solver, max(96,math.ceil(1.2*ell+66)), 12),
        ("mapped_y", BalancedSolver, max(128,math.ceil(1.7*ell+94)), 15),
        ("leaver_x_fine", Solver, max(160,math.ceil(1.45*ell+116)), 20),
    ]
    details, checks, samples = [], [], []
    for label, cls, size, nang in cases:
        model = cls(a,size,ell,angular_size=nang,poles=poles)
        fine = label=="leaver_x_fine"
        obs, frac, diag, scan = evaluate(model, poles, fine=fine)
        details.append((obs, frac))
        checks.append(dict(chi=a,ell=ell,L=L,method=label,radial_degree_or_depth=size,
                       angular_basis_size=nang, parent_last5_cheb_over_peak=max(abs(model.u0_coeff[-5:]))/
                       max(abs(model.u0_coeff)), **diag))
        if fine:
            samples.extend([dict(chi=a,ell=ell,L=L,**point) for point in scan])
            samples.append(dict(chi=a,ell=ell,L=L,n=1,j="physical",omega_re=model.omega_c.real,
                               omega_im=model.omega_c.imag,response_re=obs["physical"].real,
                               response_im=obs["physical"].imag))
            reference, f_ref = obs, frac
            reference_projection = angular(ell,a*poles[0],nang)[1] @ model.proj0
    if ell<=32:
        # ForcedLeaver uses its original 9-mode target angular basis, so its
        # parent/projection data must have that same number of harmonics.
        base = Solver(a,96,ell,angular_size=9,poles=poles)
        taylor = ForcedLeaver(base,720)
        obs, frac, diag, _ = evaluate(taylor, poles)
        details.append((obs,frac))
        checks.append(dict(chi=a,ell=ell,L=L,method="horizon_Taylor",radial_degree_or_depth=720,
                           angular_basis_size=9,parent_last_Taylor_abs=abs(taylor.u_tail),**diag))
    for (observables,fraction), row in zip(details,checks):
        for k in ("R0","R1","physical","regular"):
            row.update(cols(k,observables[k]))
            row[k+"_vs_fine_rel"] = abs(observables[k]-reference[k])/abs(reference[k])
        row["pole_fraction"] = fraction
        row["pole_fraction_vs_fine_abs"] = abs(fraction-f_ref)
    summary = dict(chi=a,ell=ell,m=ell,L=L,radial_degree=cases[-1][2],
                   angular_basis_size=cases[-1][3],pole_fraction=f_ref)
    for k in ("R1","R0","ratio","Delta","z_split","regular","physical"):
        summary.update(cols(k,reference[k]))
    summary.update(cols("omega0",poles[0]))
    summary.update(cols("omega1",poles[1]))
    summary.update(cols("angular_cubic_fundamental",reference_projection))
    summary["R1_sqrtL"] = abs(reference["R1"])*np.sqrt(L)
    summary["R0_sqrtL"] = abs(reference["R0"])*np.sqrt(L)
    summary["z_split_over_sqrtL"] = abs(reference["z_split"])/np.sqrt(L)
    summary["Delta_abs_L"] = abs(reference["Delta"])*L
    return summary, checks, samples


def main():
    totals, checks, frequencies_table, samples = [], [], [], []
    for a in SPINS:
        for ell in ELLS:
            poles, freq = frequencies(ell,a)
            summary, stability, scan = solve(ell,a,poles)
            totals.append(summary)
            checks.extend(stability)
            frequencies_table.extend(freq)
            samples.extend(scan)
            output("residues",totals)
            output("convergence",checks)
            output("poles",frequencies_table)
            output("contours",samples)
            print(f"chi={a:.1f} ell={ell} |R1|={summary['R1_abs']:.10g} F={summary['pole_fraction']:.9f}",flush=True)


if __name__=="__main__":
    main()

