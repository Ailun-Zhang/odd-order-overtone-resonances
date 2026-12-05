# Nr product test

Remnant-frame preparation, constrained regressions, variants and injection controls. Fig. 4 · Eq. (7) · S12 · Fig. S2 · Table S35.

From the repository root run

```sh
python -B results.py nr
```

The four equal-spin modulus ratios are about 0.990, 0.987, 0.999 and 1.013. This readout or plot takes seconds.


Restore optional production inputs with `python -B intermediates.py nr_product_test` from the release root. The ZIP member map and SHA-256 digests are in [intermediates.txt](../intermediates.txt).


The default strain-array regression and Fig. 4 use the quoted estimator. `edition="extended"` selects the sensitivity test in S12, “Further overtone products.”


## Quoted regression

Run python -B nr_product_test/quoted_table.py --check from the checkout root to write generated/nr/paper_table.csv. It reproduces all eight rows and all displayed digits from the complex fits in quoted_fits.csv. Each primary frame contributes 21 fits at the quoted mixing depth. Deeper mixing and both waveform variants enter the uncertainty estimate. final_arg_lo68 and final_arg_hi68 give the fit percentiles. final_err_arg_deg also includes the changes with mixing depth and waveform variant.

To calculate the complex fits from prepared waveforms, use --frames with their directory. With no directory after --frames the script uses the frame-preparation output. The quoted estimator includes the single-overtone correction calibrated for the main figure. The extended estimator additionally fits the influence of the 011 and 002 products and uses the expanded theory grid. Its records are in regression/figure_data/final_table.csv.

Use --manuscript-bytes --check to reproduce the exact original figure input including its line endings and SHA-256. The default --check uses the LF checkout copy.
