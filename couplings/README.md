# Couplings

Complex spin tables, stable pair basis and a reusable strain regression. Eqs. (5)–(7) · S5, S9, S11–S12.

From the repository root run

```sh
python -B -m unittest -v test_interfaces
```

Every synthetic fit recovers the injected complex coefficient. This readout or plot takes seconds.

## Tables and functions

`kerr_couplings.coupling(name, chi)` returns a complex value, absolute numerical error and status.
Use `channels()` and `spins(name)` to discover names and exact spin nodes.
Read `mixed.csv` for the full and reduced mixed coupling and the provisional flag.
In `same_sign.csv`, Z66_000 and Z76_000 multiply the cube of the dominant strain.
In `second_order.csv`, R44_00, R44_01 and R44_11 multiply the ordinary products;
R66_220x440 includes both orderings. Errors measure solver variation in the complex plane.
A blank error identifies a diagnostic for which no individual error was reported.
Between nodes the larger endpoint error is returned; interpolation error is unquantified.

`pair_basis.detuning(chi)` gives the complex frequency difference.
`regular_basis(t, target, delta)` also accepts exact coincidence. `dress` and `split`
convert amplitudes with the sign convention of Eq. (5).

`product_test.product_test(t, harmonics, mass, spin)` accepts complex spherical
harmonics keyed by (ell,m), with time from the strain peak in initial-mass units,
mass expressed as M_f/M_i, and strain normalized by M_f. The returned object
contains the complex coefficient, all samples, start times, depths and central
68% intervals in modulus and phase. The default reproduces the quoted S12 model. Set `edition='extended'` to include the two total-overtone-two corrections derived at spin 0.6864. The archived estimator uses its calibrated
quadratic blocks within 0.002 of the tabulated NR spins. Additional numerical
variants can be supplied as separate calls. The module docstring describes
the harmonics and parent-fit window. Run `python -m couplings.product_test` for
a noiseless example with a quadratic term, linear modes and a constant.


The absolute error for z at zero spin is the assignment in the adopted Green-function table.
