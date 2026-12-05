# Lisa

Harmonic detection thresholds and population-weighted rates. S13 · Tables S40, S41.

From the repository root run

```sh
python -B results.py lisa
```

For q ≤ 1.5 the seven rows include 1.64 and 24.83 harmonic detections per year for two heavy-seed models. This readout or plot takes seconds.


Run python -B paper_values.py lisa from the checkout root for the ranges quoted in the abstract and text. After acquiring the seven original catalogs with python fetch_data.py catalogs, run python -B lisa/recompute_rates.py to repeat the population integrals and compare every central rate in rates.csv. The output also records the number and weights of events exactly at the mass-ratio cut.
