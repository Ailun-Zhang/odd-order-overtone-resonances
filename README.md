# Odd-Order Nonlinear Overtone Resonances in Black Hole Ringdown

Code and numerical results for the Letter by **Alan Zhang**, [arXiv:2612.07949](https://arxiv.org/abs/2612.07949).

The damping rates of the overtones of a Kerr black hole are nearly proportional to
half-integers. A nonlinear product of modes of one family can therefore land on an
overtone of that family only at odd order; even orders fall between overtones.
The cubic product of the dominant (2,2) mode with itself and its conjugate lies
0.0475 linewidths from the first overtone at spin 0.7, and its third-order coupling
grows as the spin brings it closer to that pole. In a ringdown this cubic tone has a
tenth of the overtone's amplitude, and a fit absorbs it as a 0.2% shift of the
overtone frequency.

The cube of the dominant mode without a conjugate has no overtone to hide in and
appears in the (6,6) harmonic. In four equal-mass, equal-spin mergers with remnant
spins 0.69 to 0.86, the coefficient of the cube of the measured (2,2) strain in the
(6,6) strain equals the third-order Kerr coupling to 2% in modulus and 2 degrees in phase.

This repository holds the calculations behind the numbers, tables and figures of the
Letter and its Supplemental Material, and three small interfaces for reuse: the coupling
tables, a well-conditioned basis for a near-degenerate pair of tones, and the regression
that measures a product coefficient in strain data.

Three ways in:

- **Comparison with Khera and Yang.** `python -B paper_tables.py S24` prints the helicity
  channels at spin 0.692085: their sum, the sum without the two mirror-pair groups, and
  Table I of Khera and Yang, which the second sum reproduces.
- **Fig. 4 from public SXS waveforms.** `python -B results.py nr` prints the stored fits;
  [REPRODUCING.md](REPRODUCING.md) shows how to download a simulation and refit it.
- **Coupling tables.** `couplings/mixed.csv` (24 spins) and `couplings/same_sign.csv` list
  the third-order couplings with their errors; conventions in [couplings/README.md](couplings/README.md).

## Where to look

| Folder | Contents | Where in the paper |
|---|---|---|
| [spectrum/](spectrum/) | Kerr frequencies, signed mode products, eikonal action and the far-zone floor | Figs. 1–2 · S1–S4 |
| [pair_and_models/](pair_and_models/) | Causal pair, Pöschl-Teller evolution and cubic scalar on Kerr | Eq. (5) · S5–S7 · Figs. S1, S3 |
| [third_order_schwarzschild/](third_order_schwarzschild/) | Regge-Wheeler-Zerilli fields, Bondi extraction and time evolution | Eq. (6) · S8 · Tables S21, S20 |
| [third_order_kerr/](third_order_kerr/) | Second-order metrics and the mixed and same-sign third-order strain | Fig. 3 · S9, S11 · Tables S23, S24, S30, S33 |
| [overtone_fits/](overtone_fits/) | Dressed amplitudes, frequency shifts and detector-weighted fits | S10 · Table S29 |
| [nr_product_test/](nr_product_test/) | Remnant-frame preparation, constrained regressions, variants and injection controls | Fig. 4 · Eq. (7) · S12 · Fig. S2 · Table S35 |
| [lisa/](lisa/) | Harmonic detection thresholds and population-weighted rates | S13 · Tables S40, S41 |
| [near_horizon/](near_horizon/) | Primary overlaps, neutral charges, the mouth clock and subleading matching | Eq. (8) · S14 · Fig. S3 |
| [figures/](figures/) | Seven placed figures and the scripts that draw them | Figs. 1–4, S1–S3 |
| [couplings/](couplings/) | Complex spin tables, stable pair basis and a reusable strain regression | Eqs. (5)–(7) · S5, S9, S11–S12 |

The checkout is 42.2 MB. The full atlases and evolution histories can be regenerated locally.
[REPRODUCING.md](REPRODUCING.md) gives the commands and SHA-256 checks.

## Requirements

Python 3.12 with the packages in `requirements.txt`:

```sh
python -m venv .venv
. .venv/bin/activate          # Git Bash on Windows: . .venv/Scripts/activate
python -m pip install -r requirements.txt
```

The reusable interfaces need only NumPy and SciPy. Optional software for the full
calculations (compiled continued fractions, symbolic checks, waveform preparation)
is listed in [REPRODUCING.md](REPRODUCING.md).

## Quick start

Run these five commands from the repository root. They use the stored spectrum and
couplings, recover an injected complex product, and print the merger and throat results.

```sh
python -B -m couplings.pair_basis
python -B -m couplings.kerr_couplings
python -B -m couplings.product_test
python -B results.py nr
python -B near_horizon/clock/p5_final.py
```

The first command prints 0.101716 and 0.047452 linewidths. The second gives
the complex couplings and their numerical errors. The injection returns
0.032 − 0.003i from 21 fits. Timings and sample output are in [SMOKE_TESTS.md](SMOKE_TESTS.md).
The fourth prints the quoted and extended merger ratios and the quoted phase offsets.
The fifth gives the maximum reflected clock term, 1.7248 × 10⁻⁶ over one cycle.

## Reproducing a result

[PAPER_NUMBERS.md](PAPER_NUMBERS.md) indexes individual numbers. [REPRODUCING.md](REPRODUCING.md) lists, for every table and figure, the script that
produces it, the stored records it reads and the expected output. For example,
`python -B results.py schwarzschild` rebuilds the third-order Schwarzschild coupling
from its seven contributions. `python -I make_manifest.py --check` verifies the files
of the release against their SHA-256 sums.

The [resolution ladders](third_order_kerr/resolution/README.md) support Tables S23 and S25. The [radial residue check](third_order_kerr/pole_background/README.md) reproduces the pole calculation in Table S26. The [detuned-source examples](near_horizon/detuned_source/README.md) test the throat formula and fit the Kerr source samples.

## Using the couplings

```python
from couplings.kerr_couplings import coupling
z = coupling("z", 0.692085)
print(z.value, z.absolute_error)
```

Values between computed spins are interpolated linearly, and each channel has its own
spin range. The modules and CSV columns are described in
[couplings/README.md](couplings/README.md).

## License and citation

The original code and numerical results are released under the [MIT License](LICENSE).
Waveforms, population catalogs and external comparison inputs keep the terms of their archives.

If you use the code or data, please cite the Letter and this repository; [CITATION.cff](CITATION.cff) has the same information in machine-readable form.

```bibtex
@article{Zhang2026OddOrder,
  author        = {Zhang, Alan},
  title         = {Odd-Order Nonlinear Overtone Resonances in Black Hole Ringdown},
  year          = {2026},
  eprint        = {2612.07949},
  archivePrefix = {arXiv},
  primaryClass  = {gr-qc}
}

@software{Zhang2026OddOrderCode,
  author = {Zhang, Alan},
  title  = {Odd-Order Nonlinear Overtone Resonances in Black Hole Ringdown --- code and data},
  year   = {2026},
  url    = {https://github.com/Ailun-Zhang/odd-order-overtone-resonances}
}
```
