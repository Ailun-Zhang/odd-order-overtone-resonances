# Figures

Seven placed figures and the scripts that draw them. Figs. 1–4, S1–S3.

From the repository root run

```sh
python -B figures/fig4_nr_test.py
```

A PDF and PNG of the spin series appear under generated/figures. This readout or plot takes seconds.


The PDFs alongside the scripts are the author's placed figures. Each script writes a fresh rendering to `generated/figures/`. Figure 3 uses the published comparison curve. First run `python fetch_data.py comparison` and `python pair_and_models/pair/work/digitize/extract.py`. The other six plots use only release files.
