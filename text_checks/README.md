# Additional fit records

dominant_harmonic.csv gives the complex coefficient of the measured dominant-harmonic product for SXS:BBH:0305. It is obtained with dominant_fit.py from the prepared remnant frame. Select N=2 and start 0, N=4 and start 6, and N=7 and start 10 to compare representative fits. All depths and starts of the control are retained.

fit_controls.tsv gives the output of the injection, frequency displacement, higher-overtone and extraction controls. Their producers are in ../nr_product_test/regression/work: s2_synth.py, s11b_placebo.py, s14_sensitivity.py, s3b_r44_control.py, x5_validate_sr.py and s11_lin66.py. Running a waveform fit requires the prepared public SXS inputs. The compact outputs can be read directly.


quantities.csv gives the unrounded values used for text comparisons, including the drive, pole fraction, scaled coupling, strain fits and population yields. From the release root use python -B paper_values.py with kerr, spectrum, nr or lisa. For the full scalar readout use python -B text_checks/quantities.py. scientific_receipts.csv stores component-level values and test results from the independent calculations listed in PAPER_NUMBERS.md. radial_frequency_checks.csv compares the continued fraction with direct radial integration.

The earlier-tone comparison uses the published vector plot of Dyer and Moore. Acquire it with python fetch_data.py published-modes and pass it to extract_mode_amplitudes.py, followed by earlier_tone.py. The release includes the resulting minimum and maximum amplitude ratios in earlier_tone.tsv.


Each row of scientific_receipts.csv identifies its archived source excerpt in source_excerpts.tsv, the numerical field within that line, its calculation program and the associated calculation files. The excerpt table retains the ordered numerical fields, line number and digests of the original study output or numerical summary. Calculations reported only in summaries are identified by those excerpts. Mesh comparisons and fit results with distributed raw samples also appear under their respective studies.
