# Reproducing the Schwarzschild evolution

For the central value and the grid envelope run `python -B results.py schwarzschild` at the release root. To repeat the fits, use

```sh
python -B third_order_schwarzschild/evolution/work/reproduce_primary.py
```

The six arrays in `data/refit_series.npz` preserve every time sample used in the original fit. They contain the time, observed and prepared (2,2) strains at order 112, the order-112 parent at null infinity on its own time grid, and the four independently evolved order-96 exchange templates in (4,4), (2,0), (3,0), (4,0) order. The same filter and least-squares routine fit the full histories and these slices. The 15 selected windows have starts from 8 to 16 and durations of 18, 24 and 30 in remnant-mass units. Compare their results with `data/fits_vs_start.csv`, the resolution envelope in `data/measurement_summary.csv`, and the same-sign and quadratic controls in `data/production_controls.csv`.

### Full histories and controls

```sh
python -B third_order_schwarzschild/evolution/rebuild.py plan
python -B third_order_schwarzschild/evolution/rebuild.py primary
python -B third_order_schwarzschild/evolution/rebuild.py verify --primary-only
```

The primary calculation starts from the reduced source coefficients, evolves the lower fields and neutral impulse projections, constructs the physical cubic sources on both meshes, and evolves the full histories. It refits them and compares the complex amplitudes with the saved windows. The original coefficient-to-fit run recorded **50.05 seconds** on the production machine. The smaller fit-only command is timed in the smoke report.

For the additional resolution, start-time, filter, forcing and impulse checks, run `python -B third_order_schwarzschild/evolution/rebuild.py diagnostics`, then `python -B third_order_schwarzschild/evolution/rebuild.py verify`. The catalog comparison uses the QuadraticQNM input from acquisition group `quadratic`. Reduced coefficients and the small historical source grids needed by the alternative fits are supplied. The complete sweep takes longer than the primary calculation; its end-to-end runtime was not recorded. Individual producer commands and their output names are in `replay_jobs.txt`.

Both workflows write to the study copy in `generated/evolution/third_order_schwarzschild/evolution/`. `file_digests.txt` identifies the original bytes and the generating stage. `verify --data PATH` also accepts an existing data folder. Its second digest ignores text line endings, NPZ container timestamps/member order and PNG metadata. An exact-content mismatch remains visible if numerical libraries give slightly different floating-point results. The 15-window amplitude comparison provides a separate numerical test.
