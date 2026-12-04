"""Write pole_residues.md from the scalar residue scans and their low-multipole benchmarks."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[4]
_sys.path.append(str(_RELEASE_ROOT))
from release_runtime import explain_missing_inputs as _explain_missing_inputs
_explain_missing_inputs()

import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def rows(file):
    with file.open(encoding="utf-8",newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    measurements = rows(ROOT/"data"/"numeric_residues.csv")
    stability = rows(ROOT/"data"/"numeric_convergence.csv")
    poles = rows(ROOT/"data"/"numeric_poles.csv")
    archive = (_RELEASE_ROOT / 'pair_and_models/scalar_kerr')/"data"
    archived = rows(archive/"neighboring_poles.csv")
    archived_phys = rows(archive/"physical_response.csv")
    tab = {(float(r["chi"]), int(r["ell"])):r for r in measurements}

    def maximum(rs, label):
        return max(float(r[label]) for r in rs if label in r and r[label]!="")

    def value(r,k):
        return complex(float(r[k+"_re"]),float(r[k+"_im"]))

    def bench(these):
        norms, fract = [], []
        for r in these:
            key = (float(r["a"]), int(r["m"]))
            n = int(r["n"])
            if key not in tab or n>1:
                continue
            current = tab[key]
            norms.append(abs(value(current,"R"+str(n))/value(r,"residue")-1))
            if "pole_fraction_amplitude" in r:
                fract.append(abs(float(current["pole_fraction"])-float(r["pole_fraction_amplitude"])))
        return max(norms), max(fract) if fract else 0.
    old_r = bench(archived)[0]
    old_F = bench(archived_phys)[1]
    fine = [r for r in stability if r["method"]=="leaver_x_fine"]
    spectral = [r for r in stability if r["method"]!="horizon_Taylor"]
    taylor = [r for r in stability if r["method"]=="horizon_Taylor"]
    write = []
    line = write.append
    line("# Complex scalar residues in the scalar_kerr normalization")
    line("")
    line("The first-overtone residue and the reference fundamental residue both scale as "
         "\\(L^{-1/2}\\) at fixed spin. Across the computed interval the overtone fraction "
         "increases from 0.95537 to 0.99978 at zero spin and from 0.97080 to 0.99990 at spin 0.7. "
         "The off-shell source profile is fixed on the scalar_kerr hyperboloidal slice. The half-power associated "
         "with the local parity-breaking overlap refers to oscillator normalization. Comparing measured "
         "residues also brings in the distinct mode normalization at future null infinity.")
    line("")
    line("## Numerical definition")
    line("")
    line("The parent satisfies \\(u_0(1)=1\\) at future null infinity and the full real-field source "
         "has the factor three. We retain scalar_kerr's spheroidal harmonic convention \\(b^Tb=1\\). "
         "The same frozen physical source supplies both Laurent residues. At each trial complex frequency "
         "we recompute the projection of that source onto the target's spheroidal harmonic. "
         "We use \\(R_0=\\operatorname{Res}_{\\omega_0}T\\) as the parity-allowed reference, "
         "\\(\\Delta=2\\omega_0-\\bar\\omega_0-\\omega_1\\), and "
         "\\(z_{\\rm split}=R_1/\\Delta\\). A direct solve determines the full driven response "
         "\\(T(\\Omega_c)\\).")
    line("")
    line(r"For each target let \\(s=|\omega_1-\omega_0|\\) and \\(r=0.24s\\). On a circle about "
         r"\\(c=\omega_n+(0.12+0.07i)r\\), set \\(q_j=r\exp[2\pi i(j+0.31)/48]\\) and \\(w_j=c+q_j\\). "
         r"The evenly spaced quadratures are")
    line("")
    line(r"\[ R_n=\langle q_j T(w_j)\rangle, \qquad "
         r"\widehat\omega_n=c+\frac{\langle q_j^2 T(w_j)\rangle}{\langle q_j T(w_j)\rangle}, "
         r"\qquad T_{\rm reg}(\Omega_c)=\left\langle \frac{q_j T(w_j)}{w_j-\Omega_c}\right\rangle_{n=1}. \]")
    line("")
    line(r"The last formula follows by summing the interior residues at \\(\omega_1\\) and \\(\Omega_c\\). "
         r"The amplitude fraction is \\(F=|z_{\rm split}|/(|z_{\rm split}|+|T_{\rm reg}(\Omega_c)|)\\).")
    line("")
    line("## Residues and pole fractions")
    line("")
    line("All entries have \\(M=1\\), \\(m=\\ell\\), and \\(L=\\ell+1/2\\). The unrounded "
         "real and imaginary parts of the ratios and amplitudes are in the [numerical CSV](../../data/numeric_residues.csv).")
    for a in (0,.7):
        line("")
        line(f"### Spin {a:g}")
        line("")
        line("| ℓ | abs(R₁) | abs(R₀) | abs(R₁/R₀) | abs(Δ) | abs(R₁/Δ) | F |")
        line("|---:|---:|---:|---:|---:|---:|---:|")
        for r in measurements:
            if float(r["chi"])!=a:
                continue
            line(f"| {r['ell']} | "+" | ".join(f"{float(r[k]):.8g}" for k in
                ("R1_abs","R0_abs","ratio_abs","Delta_abs","z_split_abs","pole_fraction"))+" |")
    line("")
    line("## Fitted powers")
    line("")
    line("These slopes fit \\(\\log |Q|=p\\log L+q\\) with equal weight at each computed "
         "multipole through ℓ = 512. The movement with the lower cut measures sensitivity to "
         "finite-ℓ corrections.")
    line("")
    line("| Spin | ℓ minimum | p(R₁) | p(R₀) | p(R₁/R₀) | p(R₁/Δ) | p(Δ) |")
    line("|---:|---:|---:|---:|---:|---:|---:|")
    for a in (0,.7):
        for lower in (2,8,16,32,64,128):
            sample = [r for r in measurements if float(r["chi"])==a and int(r["ell"])>=lower]
            x = np.log([float(r["L"]) for r in sample])
            slopes = [np.polyfit(x, np.log([float(r[k]) for r in sample]),1)[0]
                      for k in ("R1_abs","R0_abs","ratio_abs","z_split_abs","Delta_abs")]
            line(f"| {a:g} | {lower} | "+" | ".join(f"{s:.7f}" for s in slopes)+" |")
    line("")
    line("## Validation")
    line("")
    line("We solved the scalar angular tridiagonal eigenproblem and the Leaver minimal-solution "
         "continued fraction using two precision, angular-basis and radial-depth choices. The "
         "fine calculation used 82 decimal digits, 20 angular harmonics and radial depth "
         "\\(\\max(760,3\\ell+180)\\). The second used 52 digits, 12 harmonics and "
         "\\(\\max(380,2\\ell+120)\\). The equatorial circular photon orbit seeds the positive-frequency "
         "series for both spins, with scalar_kerr's continued branches for ℓ = 2,3. The independent off-center "
         "resolvent moment tests the two root labels. The maximal changes quoted below reflect "
         "the tested refinements.")
    line("")
    line(f"- Across the two precision settings the largest absolute frequency change was {maximum(poles,'cf_refinement_abs'):.3g}. "
         f"Over ℓ ≤ 64, scalar_kerr's original double-precision CF shows a maximum difference of {maximum(poles,'cf_binary64_diff_abs'):.3g}. "
         f"On the full fine spectral grid the miscentering from the independent pole moment is at most "
         f"{max(maximum(fine,f'pole{n}_spectral_minus_cf_abs') for n in (0,1)):.3g} in frequency units. "
         "[Frequency table](../../data/numeric_poles.csv)")
    line(f"- Varying the radial Chebyshev degree and the angular basis, and switching to the mapped scalar Kerr compactification, "
         f"gave maximum relative complex changes of {maximum(spectral,'R1_vs_fine_rel'):.3g} in R₁, "
         f"{maximum(spectral,'R0_vs_fine_rel'):.3g} in R₀, {maximum(spectral,'regular_vs_fine_rel'):.3g} in the regular "
         f"part and {maximum(spectral,'physical_vs_fine_rel'):.3g} in the directly driven response. For ℓ = 512 "
         "the three original-coordinate degrees are 501, 681, and 859, and the mapped degree is 965. The "
         "angular basis sizes are respectively 9, 12, 20, and 15. [Convergence data](../../data/numeric_convergence.csv)")
    line(f"- Reducing the fine contour radius from 0.24 to 0.12 of the spacing and the number of nodes "
         f"from 48 to 24 changed R₁ by at most {maximum(fine,'R1_circle_change_rel'):.3g} and R₀ by at most "
         f"{maximum(fine,'R0_circle_change_rel'):.3g}, both relative. The separately solved physical point agrees "
         f"with the complex reconstruction at {maximum(fine,'physical_reconstruction_rel'):.3g} relative or better "
         f"on the fine grid. The largest corresponding change of F was {maximum(fine,'fraction_from_direct_difference_abs'):.3g} "
         "absolute. [Off-center contour and physical samples](../../data/numeric_contours.csv)")
    line(f"- A distinct inhomogeneous radial Taylor recurrence, using the scalar Kerr minimal-solution closure, "
         f"checks ℓ ≤ 32 with maximum complex differences of {maximum(taylor,'R1_vs_fine_rel'):.3g} and "
         f"{maximum(taylor,'R0_vs_fine_rel'):.3g} relative for R₁ and R₀. Its radial degree is 720 and its "
         f"largest direct-response difference is {maximum(taylor,'physical_vs_fine_rel'):.3g} relative. "
         f"At all four common ℓ = 2,3 and spin = 0,0.7 points, the scalar Kerr finite-line-fit residues "
         f"differ by at most {old_r:.3g} relative from the present complex contour residues. Their F differs by "
         f"at most {old_F:.3g} absolute. [Earlier complex residue table](../../../scalar_kerr/data/neighboring_poles.csv)")
    line("- At (ℓ,n) = (2,0),(16,0),(128,1),(512,1), Wolfram Language evaluated "
         "`SpheroidalEigenvalue[l,l,I c]-c^2` at the corresponding complex \\(c=0.7\\omega_n\\). "
         "The maximum relative difference against the 20-mode double-precision angular eigenvalue was "
         "3.26 × 10⁻¹⁵. At ℓ = 512, n = 1 the Wolfram value is 262646.00427428932234 + 0.0365600534373658i. At zero spin, with "
         "\\(I_j=\\sqrt{\\pi}\\,\\Gamma(j+1)/\\Gamma(j+3/2)\\), "
         "\\(C_0=I_{2\\ell}/(2\\pi I_\\ell^2)\\). The same four multipoles gave a maximum relative difference "
         "of 8.93 × 10⁻¹⁴ between this exact gamma ratio and the numerical quartic angular integral. "
         "[Wolfram angular check](check_angular.wls)")
    line("")
    line("The shrinking detuning makes a direct frequency-domain solve at the physical drive most sensitive "
         "to rounding. Fractions computed from the two contour moments keep the small regular term resolved "
         "independently of the direct subtraction. The complex remainder includes other poles and the "
         "rest of the resolvent. The reported strengths concern the scalar interaction at these two spins.")
    line("")
    line("## Reproduction")
    line("")
    line("Run `python -B work/numerical/run.py` followed by `python -B work/numerical/summarize.py` "
         "from the photon_sphere root in Python 3.12 with NumPy, SciPy, and mpmath. The frequency and driven solvers "
         "use only the local copies of [the scalar_kerr radial solver](kerr_scalar.py), [the mapped compactification]"
         "(balanced.py), and [the inhomogeneous recurrence](forced_leaver.py). The summarizer reads "
         "two archived scalar_kerr benchmark tables. To reproduce the complex angular references, run "
         "`Get[absolutePathToCheckAngularWLS]` in Wolfram Language.")
    text = "\n".join(write).replace("\\\\(","\\(").replace("\\\\)","\\)")+"\n"
    (HERE/"pole_residues.md").write_text(text,encoding="utf-8")


if __name__=="__main__":
    main()
