# Spectrum

Kerr frequencies, signed mode products, eikonal action and the far-zone floor. Figs. 1–2 · S1–S4.

From the repository root run

```sh
python -B results.py spectrum
```

At spin 0.7 the dominant cubic is 0.04745 linewidths from the first overtone. This readout or plot takes seconds.


## S2 search for coincidences

Run `python -B spectrum/atlas.py check` from the repository root. It counts the allowed signed products by magnetic quantum number, multiplies by the eligible target counts in each band and sums over the four subintervals of each main-grid interval. The primary search spans 84 parents on the low-spin grid and 99 at high spin. Extending the 25 supplementary mode tracks adds parent and target combinations at low spin. The two editions reuse the same 33 high-spin files.

| Small record in continued_fractions/data | What it checks |
|---|---|
| `atlas_modes.csv`, `atlas_coverage.csv`, `branch_summary/coverage.csv` | Mode identities, 53 main spins and each edition's per-spin counts. |
| `atlas_rankings.csv`, `branch_summary/rankings.csv` | Closest grid approaches by order and sign pattern, including target identities. |
| `atlas_accidental_refined.csv`, `branch_summary/accidental_refined.csv` | All 1,520 primary and 2,441 additional retained intervals with their direct minimizing spins, both detuning components and depth changes. |
| `ode_near_misses.csv`, `named_detunings.csv`, `deep_best_quadratic.csv` | Independent radial checks, the fixed named cubic minimum, the isolated quadratic crossing and the limiting supplementary quadratic. |
| `zdm_leading_{matches,counts}.csv` | The 114 exact identities of the leading pole formula, with both positive factors, the conjugated factor, the target and comparison counts for each sign pattern. |

The `check` command also reads the family-dependent pole tracks and the highest-ranked cubic and quintic products in `ladder/data/`. The smallest retained-box ratio is 1.27666 × 10⁻⁶ at spin 0.999968612110. The named dominant cubic reaches 1.27961 × 10⁻⁶ at 0.999941830237. The isolated quadratic reaches 1.82400 × 10⁻⁵ at 0.922573592832. These are numerical minima within the stated search windows.

### Rebuilding the full atlases

```sh
python -B spectrum/atlas.py regenerate
python -B spectrum/atlas.py verify
```

The first command runs the primary nearest-pole producer and its low-spin branch extension on the supplied frequency tracks. It writes under `generated/atlas/` and checks every spin table. Allow roughly **1–4 minutes** on a comparable machine with local storage. This estimate starts with the shipped spectra. On the original machine the first-to-last shard modification times spanned 23.1 seconds for the primary files and 9.7 seconds for the additional files. Setup, CSV encoding and digest checks add time. PyArrow and NumPy can encode identical numbers differently.

The index `atlas_files.txt` gives the spin, edition membership, row count, byte size and two SHA-256 digests for each physical file. The raw hash identifies the original compressed file. The numerical digest ignores gzip metadata and CSV spelling. It hashes rows in file order with little-endian int32 product and target IDs, three binary64 columns (real detuning, imaginary detuning and linewidth ratio), then the int32 positive target ID. Zero has positive sign in the digest. Check a separately obtained collection with `python -B spectrum/atlas.py verify --data PATH`.
