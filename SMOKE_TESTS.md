# Smoke tests

Run these commands from the checkout root with the pinned requirements installed.

| Command | Expected output |
|---|---|
| `python -B -m couplings.pair_basis` | spin 0.7   detuning / target linewidth = 0.047452 |
| `python -B -m couplings.kerr_couplings` | R66_220x440(0.6864) = 0.5327970-0.0051272j   /value/ = 0.5328217   error = 1e-06 |
| `python -B -m couplings.product_test` | Central 68% in modulus 0.0321403 to 0.0321403 |
| `python -B results.py nr` | SXS:BBH_ExtCCE:0004  0.85781      1.0132         +1.69            1.0161 |
| `python -B near_horizon/clock/p5_final.py` | max /eps^2 K_refl/ over a cycle = 1.7248028e-6   ratio to 0.0057148 = 0.00030181333   period in log eps = 1.531790084 |
| `python -B -m unittest -v test_interfaces` | OK |
| `python -B results.py spectrum` | 1.0e-14       1.658884 |
| `python -B results.py models` | spin 0.900  pole fraction = 0.95668 |
| `python -B results.py schwarzschild` | Time evolution, 15 windows   0.13432120+0.01673070j   largest excursion 0.002568 |
| `python -B results.py fits` |   LISA         257        516       9300 |
| `python -B results.py lisa` | LSnodB20noSN 322.511 0.0604365 0.0250975 |
| `python -B results.py horizon` | The subleading unreflected gravitational drive still requires the wave-zone and Bondi endpoint projection. |
| `python -B paper_tables.py S1` | S1  Synchronous angular spectrum |
| `python -B paper_tables.py S2` | S2  Two-family detuning |
| `python -B paper_tables.py S3` | S3  Even-order rung distances |
| `python -B paper_tables.py S4` | S4  Cubic and quadratic targets |
| `python -B paper_tables.py S5` | S5  Supplementary exceptions |
| `python -B paper_tables.py S6` | S6  Mixed-overtone distances |
| `python -B paper_tables.py S7` | S7  Photon-orbit estimate |
| `python -B paper_tables.py S8` | S8  Near-extremal floors |
| `python -B paper_tables.py S9` | S9  Channel reflection bounds |
| `python -B paper_tables.py S10` | S10  Smooth angular coefficient |
| `python -B paper_tables.py S11` | S11  Near-extremal detuning |
| `python -B paper_tables.py S12` | S12  Deep MST solution |
| `python -B paper_tables.py S13` | S13  Template condition numbers |
| `python -B paper_tables.py S14` | S14  Barrier detuning scan |
| `python -B paper_tables.py S15` | S15  Scalar time-domain extraction |
| `python -B paper_tables.py S16` | S16  Scalar Kerr pole fractions |
| `python -B paper_tables.py S17` | S17  Laurent terms |
| `python -B paper_tables.py S18` | S18  Photon-sphere parity |
| `python -B paper_tables.py S19` | S19  Schwarzschild validation |
| `python -B paper_tables.py S20` | S20  Bondi contributions |
| `python -B paper_tables.py S21` | S21  Six Schwarzschild channels |
| `python -B paper_tables.py S22` | S22  Off-cut Kerr benchmark |
| `python -B paper_tables.py S23` | S23  Mixed Kerr coupling and drive |
| `python -B paper_tables.py S24` | S24  Helicity decomposition |
| `python -B paper_tables.py S25` | S25  Complex errors and resolution basis |
| `python -B paper_tables.py S26` | S26  Pole and background |
| `python -B paper_tables.py S27` | S27  Overtone fit calibration |
| `python -B paper_tables.py S28` | S28  Imaginary detuning |
| `python -B paper_tables.py S29` | S29  Frequency bias thresholds |
| `python -B paper_tables.py S30` | S30  Same-sign cubic coupling |
| `python -B paper_tables.py S31` | S31  Same-sign numerical variations |
| `python -B paper_tables.py S32` | S32  Single-overtone product |
| `python -B paper_tables.py S33` | S33  Quadratic fourth harmonic |
| `python -B paper_tables.py S34` | S34  Quadratic sixth harmonic |
| `python -B paper_tables.py S35` | S35  Cubic strain regression |
| `python -B paper_tables.py S36` | S36  Start-time residuals |
| `python -B paper_tables.py S37` | S37  Higher-overtone products |
| `python -B paper_tables.py S38` | S38  Extended strain regression |
| `python -B paper_tables.py S39` | S39  Sixth-harmonic components |
| `python -B paper_tables.py S40` | S40  LISA thresholds |
| `python -B paper_tables.py S41` | S41  Population rates |
| `python -B paper_tables.py S42` | S42  Matched scalar residue |
| `python -B paper_tables.py S43` | S43  Reflection scaling |
| `python -B third_order_kerr/resolution/check.py` | Alternative comparison, not part of the budget: chi=0 Green angular spread (finest tolerances), 4.4384503e-08. Spread between the finest contours of the radial Green-function evaluation. |
| `python -B third_order_kerr/pole_background/pole_table.py` | 0.995  -34.67172184  38.40011397  42.38669788  -36.19931933  6.4487703  0.9219072345  -101.9262438 |
| `python -B third_order_kerr/pole_background/residue_functional.py` | 9 source grids; maximum relative errors R0=5.291e-13, R1=3.924e-11 |
| `python -B near_horizon/detuned_source/closed_form.py` | Maximum overtone residue at zero detuning, relative to R0 6.447e-53 |
| `python -B near_horizon/detuned_source/continuation.py` | (R1/R0)/(-eta) for a source multiplied by (1+eta*u): (0.298104772411 + 0.359580063912j) |
| `python -B near_horizon/detuned_source/profile_fit.py` | chi=0.995  relative rms=6.944% |
| `python -B paper_values.py kerr` | chi=0.995 rho=-0.19051431-0.90200734j /rho/=0.92190723 phase=-101.92624 deg; fundamental part=47.04315-34.17215j, overtone part=-34.67172+38.40011j |
| `python -B paper_values.py spectrum` | chi=.7 ell=32 exact 0.0022471842 action 0.0022496902 relative error 0.111516% |
| `python -B paper_values.py nr` | NR raw h66/h22^3 at t = -30 M 0.02203 29.57 |
| `python -B paper_values.py lisa` | Four-year heavy-seed expectation at three standard deviations: 0.434908 to 1.5214. |
| `python -B third_order_kerr/resolution/controls.py` | 0.995 / edge / D / -50 / 0.03 / 240 / 240 / 0.0044177653 |
| `python -B third_order_kerr/pole_background/radial_bands.py` | 10/epsilon to infinity / -1.91503234114e-36+4.83667336789e-35j / 6.3555295e-33 |
| `python -B text_checks/analytic_checks.py` | Complex reflection period pi/delta, gravitational (2,2): 1.53179008410088 |
| `python -B text_checks/linear_crosscheck.py` | 0.999 0.0002376189602736112 0.0002613716717193144 0.0006143329601871982 |
| `python -B nr_product_test/quoted_table.py --check` | The generated CSV matches the quoted table byte for byte. |
| `python -B nr_product_test/quoted_table.py --check --manuscript-bytes` | The generated CSV matches the quoted table byte for byte. |
| `python -B third_order_kerr/resolution/check.py --rebuild generated/error_budget.csv` | Alternative comparison, not part of the budget: chi=0 Green angular spread (finest tolerances), 4.4384503e-08. Spread between the finest contours of the radial Green-function evaluation. |
| `python -B third_order_kerr/resolution/native_response.py --spin 0.9925` | 0.9925 / 1.9324073e-06 / 3.8648146e-06 / 0.0001348467 / 0.00013646243 |
| `python -B spectrum/atlas.py check` | Supplementary quadratic, epsilon=1e-06: Im C1=0.011109222932, Re C2=0.114614198, d=0.0023707099 |
| `python -B intermediates.py --check` | 385 optional records verified. |
| `python -B third_order_schwarzschild/evolution/rebuild.py plan` | summary   python -B work/summarize_td.py |
| `python -B third_order_kerr/mixed/work/spin_table.py` | 0.995,7.7148034,2.2008237,7.0e-2,2.7559702,4.1474219,final |
| `python -B third_order_schwarzschild/evolution/work/reproduce_primary.py` | Median z = 0.1343212016 +0.0167307013i; maximum difference across 15 delivered windows = 1.25e-16 |
| `python -B pair_and_models/scalar_kerr/work/checks/verify.py` | 22 table, independent circle/line 3.35e-09, physical reconstruction 3.95e-08 |
| `python -B fetch_data.py --list` | sxs-0305          71 files   CC0-1.0 |
| `python -B figures/fig1_ladder.py` | Plot in generated/figures/ (Fig. 3 also needs the comparison curve). |
| `python -B figures/fig2_detuning.py` | Plot in generated/figures/ (Fig. 3 also needs the comparison curve). |
| `python -B figures/fig4_nr_test.py` | Plot in generated/figures/ (Fig. 3 also needs the comparison curve). |
| `python -B figures/figS1_pole.py` | Plot in generated/figures/ (Fig. 3 also needs the comparison curve). |
| `python -B figures/figS2_start_times.py` | Plot in generated/figures/ (Fig. 3 also needs the comparison curve). |
| `python -B figures/figS3_residue.py` | Plot in generated/figures/ (Fig. 3 also needs the comparison curve). |
| `python -B pair_and_models/pair/work/digitize/extract.py` | 11c1 +0.03220807-0.01480745i spline abs error 2.118e-06; linear 0.0001465 |
| `python -B figures/fig3_kerr_coupling.py` | Plot in generated/figures/ (Fig. 3 also needs the comparison curve). |

The five quick-start commands took 0.41 seconds in the offline test environment.
