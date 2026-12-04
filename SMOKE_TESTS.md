# Smoke tests

Clean copy on Windows 11 with CPython 3.12.13. A new virtual environment was installed from requirements.txt with the package index disabled. The local wheelhouse combined cached wheels with locally repackaged installed distributions and the native libraries of the base CPython installation. The tests imported their packages from the isolated environment. BLAS, OpenMP and MKL each used one thread.

## Quick start

Total elapsed time for the five README commands was **0.70 seconds**, including interpreter startup. Installation is timed separately.

```text
$ python -B -m couplings.pair_basis
spin 0.0   detuning / target linewidth = 0.101716
spin 0.7   detuning / target linewidth = 0.047452
0.172 s
```

```text
$ python -B -m couplings.kerr_couplings
z(0) = 0.1349724+0.0172576j   |value| = 0.1360713   error = 1e-08
z(0.692085) = 0.3983270+0.0899917j   |value| = 0.4083661   error = 0.0001
Z66_000(0.6864) = 0.0336179-0.0019736j   |value| = 0.0336758   error = 3e-07
R66_220x440(0.6864) = 0.5327970-0.0051272j   |value| = 0.5328217   error = 1e-06
0.172 s
```

```text
$ python -B -m couplings.product_test
Injected 0.0320000-0.0030000j   recovered 0.0320000-0.0030000j   fits 21
Central 68% in modulus 0.0321403 to 0.0321403
0.187 s
```

```text
$ python -B results.py nr
Simulation             spin     paper |Z|/theory    phase (deg)    extended |Z|/theory
SXS:BBH_ExtCCE:0001  0.68644      0.9897         +1.92            0.9969
SXS:BBH_ExtCCE:0005  0.68630      0.9905         +2.29            0.9976
SXS:BBH_ExtCCE:0006  0.68587      0.9918         +3.11            0.9988
SXS:BBH_ExtCCE:0007  0.68515      0.9922         +4.28            0.9990
SXS:BBH:0305         0.69208      1.0383         +0.59            1.0460
SXS:BBH_ExtCCE:0002  0.74643      0.9874         +2.30            0.9973
SXS:BBH_ExtCCE:0003  0.80376      0.9987         +2.06            1.0001
SXS:BBH_ExtCCE:0004  0.85781      1.0132         +1.69            1.0161
0.094 s
```

```text
$ python -B near_horizon/clock/p5_final.py
R = -4.10185793236   (-2 delta = -4.10185793236 )
p/8pi = (0.01989436789 - 0.08160387072j)   |p/8pi| = 0.08399391401
eps^2 K_refl = (p/8pi)|b0| sqrt(1+R^2) cos(phi_b - atan R),  phi_b = -2 delta log eps + const
max |eps^2 K_refl| over a cycle = 1.7248028e-6   ratio to 0.0057148 = 0.00030181333   period in log eps = 1.531790084
0.078 s
```

## Other checks

| Command or check | Seconds | Observed output |
|---|---:|---|
| `python -m venv .venv` | 4.016 | Exit 0 |
| `python -m pip install --no-index --find-links <offline-wheelhouse> -r requirements.txt` | 39.187 | Installed every pinned requirement offline. |
| `python -m pip check` | 0.485 | No broken requirements found. |
| `Check pinned imports inside the isolated environment` | 1.765 | numpy==2.5.1, scipy==1.17.1, matplotlib==3.11.0, pandas==3.0.3, sympy==1.14.0, mpmath==1.3.0, threadpoolctl==3.6.0, PyMuPDF==1.27.2.2, h5py==3.16.0, requests==2.34.2 |
| `python -B -m unittest -v test_interfaces` | 0.344 | Ran 5 tests in 0.140s · OK |
| `python -B results.py spectrum` | 0.078 | 1.0e-14       1.658884 |
| `python -B results.py models` | 0.094 | spin 0.900  pole fraction = 0.95668 |
| `python -B results.py schwarzschild` | 0.109 | Time evolution, 15 windows   0.13432120+0.01673070j   largest excursion 0.002568 |
| `python -B results.py fits` | 0.094 |   LISA         257        516       9300 |
| `python -B results.py lisa` | 0.078 | LSnodB20noSN 322.511 0.0604365 0.0250975 |
| `python -B results.py horizon` | 0.078 | The subleading unreflected gravitational drive still requires the wave-zone and Bondi endpoint projection. |
| `python -B paper_tables.py S1` | 0.063 | 0.999,32,0.9846153846153847,1.0530173330848651,0.47413090338977293,0.021160681519196416,-6.766656810679507e-06,-1.5818958238417622e-07,0.0211598209626206,-6.480548338968291e-06,-1.581221345767902e-07,15.406620012790617,-0.010577637378693926 |
| `python -B paper_tables.py S2` | 0.063 | 1.0e-14,0.000000141421356237309151326778279,0.999999854977303358586023791,-0.0000000353556479853148245916308149,0.999999854976008369749603184,-0.000000106065752791510199578852438,1.75950811192610363062896011e-12,0.00001658884291694707696650 |
| `python -B paper_tables.py S3` | 0.078 | 3,0.9999999999992187,1.2500111538929703e-06,1,28,multidomain_p,data/scan_profiles/m3_phi3_a0p9999999999992187_D_N28.csv,1.4999987888367308,-9.37498790722299e-07,1.4999987888400466,-9.375097429717479e-07,7.64996046917017e-07,7.02631228481737 |
| `python -B paper_tables.py S4` | 0.063 | 11c1,73,0.002313149470062707,-0.03081904595839727,1.178304576894873,0.39831910022731265,1.2438085791380045 |
| `python -B paper_tables.py S5` | 0.078 | full_separately_solved,total,,,,0.13854500880307308,0.019281306224406505,-0.0028383525920376673,-0.013683965141095721,-0.0007342081076297717,0.011660203697011597,0.13497244810340564,0.017257544780322383,-1.058594082520546e-11,4.997653335826 |
| `python -B paper_tables.py S6` | 0.062 | 0.9, 0.7967696428028814, 0.29502794275758887, 0.00025, 0.40153289933281944, 0.24246600727368156, final |
| `python -B paper_tables.py S7` | 0.078 | 0.692085, 3, BBB, -1.1576012395118959e-08, 5.3415270992450395e-09 |
| `python -B paper_tables.py S8` | 0.063 | Stacking (SM, O5, rho_RD = 30, 100 events): Z = 0.617 (two modes), 0.0349 (five); events for Z = 3: 2363 and 738444 |
| `python -B paper_tables.py S9` | 0.078 | Z76_000, 0.95, 0.00682, -0.0007106, 3e-08, reported |
| `python -B paper_tables.py S10` | 0.078 | R44_11, 0.8578, 0.130252671, 0.004661119, 5e-06, reported |
| `python -B paper_tables.py S11` | 0.078 | SXS:BBH_ExtCCE:0004,"q=1, +0.6/+0.6",0.857809,0.926838,0.02970,1.25,L66-0,0.02913,0.00066,0.02846,0.02973,-1.11,2.56,-2.11,1.85,0.0287138,-0.0014009,0.02875,-2.79,1.0132,1.69 |
| `python -B paper_tables.py S12` | 0.078 |  M_z  1.0e+08 (c  8.68) q3 quad free : actual 10824/4388/2222/1279 / face-on-eq 16348/9280/7993/8322 / Bhagwat-quoted 1002/569/490/510 |
| `python -B paper_tables.py S13` | 0.094 | LSnodB20noSN,322.511,0.0604365,0.0250975 |
| `python -B spectrum/atlas.py check` | 0.125 | Supplementary quadratic, epsilon=1e-06: Im C1=0.011109222932, Re C2=0.114614198, d=0.0023707099 |
| `python -B intermediates.py --check` | 3.422 | 504 optional records verified. |
| `python -B third_order_schwarzschild/evolution/rebuild.py plan` | 0.109 | summary   python -B work/summarize_td.py |
| `Compact release validation (physics)` | 2.672 | 384 sampled quadratic and cubic rows regenerated with the released nearest-pole kernel. Numeric digests agree across CSV/gzip encodings. |
| `Compact release validation (archive)` | 1.985 | Read back all 328 local source-file byte counts and SHA-256 digests. |
| `Compact release validation (refit)` | 0.375 | All six refit arrays match the source samples bit for bit. |
| `Future mixed-spin ingestion using isolated fixtures` | 0.281 | High-spin ingestion passed: incomplete pair withheld, provisional point added, new resolution selected, both final uncertainties ingested. |
| `python -B third_order_kerr/mixed/work/spin_table.py` | 0.172 | chi=0 reference (helicity EEE): 0.134972+0.017257i |
| `python -B third_order_schwarzschild/evolution/work/reproduce_primary.py` | 2.359 | Median z = 0.1343212016 +0.0167307013i; maximum difference across 15 delivered windows = 1.25e-16 |
| `python -B pair_and_models/scalar_kerr/work/checks/verify.py` | 0.828 | 22 table, independent circle/line 3.35e-09, physical reconstruction 3.95e-08 |
| `python -B fetch_data.py --list` | 0.141 | sxs-0305          71 files   CC0-1.0 |
| `Missing SXS input diagnostic` | 0.094 | Missing or changed external_data/extcce/0001/Lev4/metadata.json. Run python fetch_data.py sxs-0001 |
| `Missing SISSA input diagnostic` | 0.484 | Missing missing.dat.bz2. Run python fetch_data.py catalogs from the release root. |
| `Missing comparison input diagnostic` | 1.000 | Figure 3 needs the published comparison curve. Run python fetch_data.py comparison, then python pair_and_models/pair/work/digitize/extract.py. |
| `python -B figures/fig1_ladder.py` | 1.734 | no automatic problems found |
| `python -B figures/fig2_detuning.py` | 1.672 | no automatic problems found |
| `python -B figures/fig4_nr_test.py` | 1.453 | saved; theory spins [np.float64(0.0), np.float64(0.15), np.float64(0.3), np.float64(0.4716), np.float64(0.5), np.float64(0.6864), np.float64(0.692085), np.float64(0.7464), np.float64(0.8), np.float64(0.8038), np.float64(0.8578), np.float64( |
| `python -B figures/figS1_pole.py` | 1.485 | problems: [] |
| `python -B figures/figS2_start_times.py` | 1.468 | problems: [] |
| `python -B figures/figS3_residue.py` | 1.547 | no automatic problems found |
| `python -B fetch_data.py comparison --check` | 0.125 | SHA-256 verified for comparison |
| `python -B pair_and_models/pair/work/digitize/extract.py` | 1.516 | 11c1 +0.03220807-0.01480745i spline abs error 2.118e-06; linear 0.0001465 |
| `python -B figures/fig3_kerr_coupling.py` | 1.484 | problems: [] |
| `Check all eight primary NR frames and stored per-fit scan` | 3.094 | extended: all 168 primary fits, eight central values and eight combined modulus/phase errors match the records. |
| `Compare manuscript table cells with producer records` | 0.188 | 404 fields, 0 differences [] |
| `Check published figure and table links, records and size limit` | 0.437 | Seven one-page plot PDFs rendered and compared with the manuscript figure files. |
| `Restore all optional records into the test copy` | 4.344 | 504 optional records verified and restored. |
| `Check the restored copies against the ZIP index` | 3.656 | 504 optional records verified. |
| `Check the public text policy on positive and technical controls` | 0.250 | Forbidden markers rejected with file and line. Technical terms, timestamp data and identifiers passed. |
| `Run the five release-record validators` | 4.594 | spectrum/ladder/work/check_results.py passed |
| `Check renamed result destinations and diagnostic labels` | 25.860 | All eight writers checked, including 9 channel cases. Stored numeric outputs, array contents and data keys agree after the metadata renames. |

Waveforms were read from previously prepared local frames for the regression check. The Fig. 3 comparison used a local copy of the hash-pinned reference PDF. No downloads or heavy field solves were run. The primary-frame check covers all 336 fits in the quoted and extended models and both bounds of each central interval. The remnant-frame variants and the extra mixing mode reproduce the combined modulus and phase errors for all eight simulations in both models.

The manifest was generated after this report was added and checked in a second fresh copy with `python -I make_manifest.py --check`. Full-grid evolution, new CCE frame solves, live archive transport and execution on Linux or macOS were outside the measured checks.

At 160 dpi the placed and regenerated figure rasters are identical for 1, 2, 3, 4, S1, S2, S3.
