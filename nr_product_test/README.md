# Nr product test

Remnant-frame preparation, constrained regressions, variants and injection controls. Fig. 4 · Eq. (7) · S12 · Fig. S2 · Table S35.

From the repository root run

```sh
python -B results.py nr
```

The four equal-spin modulus ratios are about 0.990, 0.987, 0.999 and 1.013. This readout or plot takes seconds.


Restore optional production inputs with `python -B intermediates.py nr_product_test` from the release root. The ZIP member map and SHA-256 digests are in [intermediates.txt](../intermediates.txt).


The default strain-array regression and Fig. 4 use the quoted estimator. `edition="extended"` selects the sensitivity test in S12, “Further overtone products.”
