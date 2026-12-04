# Nr product test

Remnant-frame preparation, constrained regressions, variants and injection controls. Fig. 4 · Eq. (7) · S12 · Fig. S2 · Table S11.

From the repository root run

```sh
python -B results.py nr
```

The quoted equal-spin modulus ratios are 0.9897, 0.9874, 0.9987, 1.0132. This readout or plot takes seconds.


The equal-spin ratios in manuscript Table S11 are 0.9897, 0.9874, 0.9987, 1.0132. The sensitivity test in S12, “Further overtone products,” gives 0.9969, 0.9973, 1.0001, 1.0161. The default Fig. 4 command uses the quoted table. Supply `--extended` to draw the separate sensitivity test.


Restore optional production inputs with `python -B intermediates.py nr_product_test` from the release root. The ZIP member map and SHA-256 digests are in [intermediates.txt](../intermediates.txt).


The default strain-array regression and Fig. 4 use the quoted estimator. `edition="extended"` selects the sensitivity test in S12, “Further overtone products.”
