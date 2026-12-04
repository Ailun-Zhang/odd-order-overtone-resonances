# Figures

Seven placed figures and the scripts that draw them. Figs. 1–4, S1–S3.

From the repository root run

```sh
python -B figures/fig4_nr_test.py
```

A PDF and PNG of the spin series appear under generated/figures. This readout or plot takes seconds.


The PDFs alongside the scripts are the author's placed figures. Each script writes a fresh rendering to `generated/figures/`. Figure 3 uses the published comparison curve. First run `python fetch_data.py comparison` and `python pair_and_models/pair/work/digitize/extract.py`. The other six plots use only release files.


## High-spin frequencies

Fig. 3 reads the adopted strain and the continued (2,2) mode tracks. To regenerate the frequency CSVs, compile the binary64 C99 kernel in spectrum/continued_fractions/work/solver/ as described in leaver.py. From the checkout root run:

```sh
python -B figures/qnm_22_highspin.py
python -B figures/qnm_22_highspin.py 0.9975 0.000625
```

Both continued-fraction depths are evaluated at each node. delta_depth_abs is their complex distance. The figure redraw reads the stored CSVs.
