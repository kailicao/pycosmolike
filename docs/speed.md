# Speed

## The current figures

On Dec 3, 2026, on a cluster node, further measures in both versions brought the real-space vector to 0.233 s in the classes and 0.259 s in the translation (the C 0.336 s), and the full covariance to 209.5 s on one thread and 71.6 s on four (the C 279.1 s and 88.6 s), every result bit for bit as before. The vectorized exponential made the covariance at full accuracy 14% faster on one thread ([`docs/checks/real-space.md`](checks/real-space.md), Dec 3, 2026). On Dec 8, 2026, the Fourier vector took 0.011 s with Limber galaxy–galaxy lensing and clustering and 0.025 s without, the first vector of a process on an empty Numba cache about 20 s (real space) while its kernels compile, and the full Fourier covariance 83 s on one thread; a process computing vectors needs under 1 GB of memory, the full real-space covariance 1.8 GB (Dec 8, 2026, below). On Dec 17, 2026, the classes' real-space sums over multipoles as BLAS products and the power reads' logarithms taken once brought the steady real-space vector to 0.176 s (from 0.228 s), within the tolerance against the translation (Dec 17, 2026, below). How the kernels are written is in [`docs/conventions.md`](conventions.md) (Speed); the measurements, by date, follow. The scripts the dated sections name (`tests/test_kernels.py`, `tests/dv_bench.py`, `cov_run.py`, `fourier_dv.py`, `fourier_project.py`'s runs of the translation) and the plain loops they compare with are on the branch `legacy`; the measurements up to Nov 19, 2026 were made on the translation, before the classes existed.

## Dec 22, 2026: what the newer options cost

DC1's real-space settings, one thread, on a node busy with other runs ([`dev/option_times.py`](../dev/option_times.py)): the ratios matter, not the times.

| Vector | Time (ms) | Of the default |
|---|---|---|
| default | 193 | 1 |
| smooth (`nonlimber_tolerance` 0, `source_edge` 3.99) | 219 | 1.14 |
| `sky: flat` | 182 | 0.94 |
| `angular_bins: centers` | 179 | 0.93 |
| the lenses' magnification | 246 | 1.27 |
| TATT | 580 | 3.0 |
| gravity (`mu0`, `sigma0`), its tables included | 617 | 3.2 |

| Covariance, `low=True` | Time (s) | Of the default |
|---|---|---|
| default | 32.3 | 1 |
| `alignments: linear` | 32.8 | 1.02 |
| `alignments: tatt` | 47.1 | 1.46 |
| `nonlinear_bias: tree_level` | 44.2 | 1.37 |

Gravity's time is the change of the tables, which a chain repeats only where the cosmology or gravity moves.

## Nov 15, 2026: Numba kernels for the data vectors

The data vectors' hot loops got Numba kernels, as the covariance's had ([`docs/conventions.md`](conventions.md), Speed). A profile of the real-space vector found its time in the Legendre sums of ξ±, γt, and w, the reads of the C_l tables at every integer multipole (`limber_fill_interp`, through `simde.py`'s emulated gathers and fused multiply-adds), the bin-averaged kernels (4.5 million calls of `set_bin_average`), the three Limber engines (the RSD kernel `W_RSD` alone 677,000 calls), the non-Limber γt and w (FFTLog), and the lensing efficiencies; the setup's, in `read_table`, which parsed the covariance's 22.5 million numbers one by one. Each now runs compiled, the functions they call from other modules through compiled twins, in the plain loops' operations and order.

One-thread wall time at the real-space ML point, a second run (the first after an edit recompiles the edited kernels), and peak memory:

| Vector | before | with the kernels | the C |
|---|---|---|---|
| real space, `"3ab49b0"`: setup / vector | 40.2 s / 135.5 s | 4.0 s / 2.6 s | 4 s / 0.5 s |
| real space, `"dc1"`: setup / vector | 49.3 s / 144.1 s (Nov 14) | 4.3 s / 1.5 s | |
| Fourier space, `fourier_dv.py`, in all | 21.8 s (`"dc1"`: 17.6 s) | 2.0 s (`"dc1"`: 1.9 s) | 0.6 s (Nov 13) |
| Fourier project, `"dc1"`: setup / vector | | 2.4 s / 0.3 s | |
| peak memory, real space | 0.72 GB | 0.82 GB | |

Every vector is identical bit for bit to the one the plain loops give: real space in `"3ab49b0"` and `"dc1"`, both vectors of `fourier_dv.py` in each version, and the Fourier project's `"dc1"` vector. `test_kernels.py`'s new cases (the real-space functions at LMAX = 3000 with every cache rebuilt, the Fourier spectra, `read_table` on the challenge's seven tables (37.1 million values) and on 21 malformed or unusual texts, the inverse covariance) are identical too, compared by their 64-bit patterns.

Two findings on the way:

- **NumPy's complex division is not CPython's.** The plain FFTLog loop divides NumPy scalars (the Lanczos coefficients are a NumPy array, and so are the Gamma ratios it recurs on), which NumPy does by Smith's method with one division and a reciprocal scale, while CPython and Numba divide twice; the two differ in the last bit. A first kernel differed from the plain loop by up to 2.2e-17 in 524 of the 2,115 entries; `_complex.cdiv_np` divides as NumPy does, and the kernel then agreed bit for bit. In the same way the kernels' complex `log`, `exp`, and `sin` follow CPython's cmath (whose `log` goes through the C library's `hypot`, not Python's `math.hypot`), checked on 300,000 random arguments.
- **`read_table`'s fast path** reads a file of plain decimal fields with NumPy's parser, which rounds correctly as `strtod` does: the same doubles on every value of the challenge's tables. A field NumPy cannot read whole (such as `3e`, which `strtod` reads as 3) sends the file to the plain parser; a first version let NumPy's error through.

The non-Limber w's FFTLog sum (`C_cl_tomo_core`, about 1.4 s of the real-space vector's 2.6 s), whose loops have the same form as the non-Limber γt's, got its kernel after the next section's changes: The real-space `"3ab49b0"` vector then takes 1.1 s after a 4.2 s setup (2.2 times the C) and `fourier_dv.py` 1.8 s, both bit for bit the same as before.

## Nov 17–18, 2026: the covariance's speed, and the parallel kernels

The covariance through `cov_run.py` at the real-space ML point, the C's default build (`cov_run.py c:default`) against the Python (`cov_run.py py`). Wall times of the covariance from the runs' own stage stamps, the process's CPU time and peak memory from `/usr/bin/time -v`; each run started with the machine otherwise idle (1-minute load average under 1.5). Single runs: The same job varies by up to about 30% between runs on this machine.

**What a block of rows saves.** `compute_forecast`'s docstring (the core's `cosmolike_notebook_utils/covariance/forecast.py`): "A subset only reduces measured rows; all internal crossed spectra remain." The Gaussian spectra of all field pairs, the angular operators, and the 672 matter shells do not depend on the rows; only the Gaussian blocks (one task per pair of rows), the observable signals, and the final SSC and connected projection shrink. A block of rows thus compares every stage but the Gaussian blocks, which it measures on 55 of the 10,011 tasks.

**A fair comparison with the C,** before the changes below and after them, in seconds per stage (cumulative stamps turned into stage times):

| Run | Gaussian spectra | geometry | Gaussian blocks | before shell 1 | 672 shells | SSC, cNG | covariance (wall) | CPU (user + sys) | peak memory |
|---|---|---|---|---|---|---|---|---|---|
| `COV_LOW=1`, all 141 rows, C, 1 thread | 3.3 | 0.0 | 1.7 | 2.3 | 19.3 | 1.6 | 28.4 | 33.7 | 0.50 GB |
| `COV_LOW=1`, all rows, C, 4 threads | 2.4 | 0.0 | 1.0 | 0.2 | 8.3 | 0.7 | 12.6 | 55.0 | 0.50 GB |
| `COV_LOW=1`, all rows, Python before, 1 thread | 21.3 | 0.3 | 10.8 | 19.6 | 21.5 | 8.9 | 82.4 | 85.3 | 0.59 GB |
| full accuracy, rows 0:10, C, 1 thread | 44.9 | 1.8 | 0.8 | 2.1 | 167.8 | 0.1 | 217.6 | 220.1 | 1.68 GB |
| full accuracy, rows 0:10, C, 4 threads | 20.9 | 0.8 | 1.2 | 1.5 | 86.3 | 0.1 | 110.8 | 431.5 | 1.73 GB |
| full accuracy, rows 0:10, Python before, 1 thread | 343.2 | 6.1 | 14.6 | 133.6 | 281.9 | 0.8 | 780.2 | 783.0 | 1.79 GB |
| full accuracy, rows 0:10, Python after, 1 thread | 69.1 | 5.5 | 0.9 | 3.7 | 200.7 | 0.6 | 280.7 | 284.5 | 1.78 GB |
| full accuracy, rows 0:10, Python after, 4 threads | 50.7–53.0 | | | | | | 133.9–140.8 | 311–322 | 1.79 GB |

(The process CPU includes about 15–20 s of imports and setup outside the covariance. The C's CPU on four threads exceeds its CPU on one, since OpenMP's waiting threads spin. The last row is four runs, Nov 18, two under each threading layer, below; a first four-thread run on Nov 17 took 207.1 s, slowed by other jobs on the machine.)

The C runs 2.3 times faster on four threads than on one at `COV_LOW=1` and 2.0 times on the block, with identical results; the 43 s on four threads at `COV_LOW=1` given in [`docs/checks/covariance.md`](checks/covariance.md) (Nov 13) was not reproduced (12.6 s), and that run's conditions are not recorded. Before the changes, the Python on one thread took 2.9 times the C's time at `COV_LOW=1` and 3.6 times on the full-accuracy block; by stage, the Gaussian spectra 7.6 times, the σ² tables before the first shell 64 times, and the shells 1.7 times. After them, the block takes 1.29 times the C's time on one thread (280.7 s against 217.6 s) and about 1.2 times on four (about 135 s against 110.8 s).

**What changed** (each kernel beside its plain loop, the plain loops unchanged; the rules in [`docs/conventions.md`](conventions.md), Speed), from a profile of the block: the lensing efficiencies' n(z) loop (`spectra_cov._lensing_efficiency_cov_density_nb`, about 170 s before), the σ² tables (`cosmo3D.sigma2_fields_build`, three kernels per scale factor around NumPy's FFTs), the non-Limber per-multipole transfer loops (`nonlimber_cov`), the k grids of the FFTLog (`fftlog_cov`), and the finiteness scans and copies of `matrix_interface_cov`, `production_interface_cov`, and `components_interface_cov` (NumPy, the same decisions and copies); parallel over independent items: the tree averages of the shells (`_tree_averages_logk_cov_nb`, over blocks of 128 pairs), the Limber sums (over multipoles), the Gaussian and connected matrices (`assembly_cov`, over their tasks), and the halo moments (`halo_cov`). The Gaussian projection (`_gaussian_project_cov_nb`) now advances all its sums together, one multipole at a time, over copies of the operators transposed in chunks of 256 multipoles: one Gaussian task at full accuracy (15 × 15 bins, 99,999 multipoles) 28–37 ms → 8.3–8.8 ms per call, and 7.1 ms with its columns padded to a multiple of 4 ([`docs/conventions.md`](conventions.md), Speed: SIMD lanes). Variants that kept two or four columns side by side in a small array (13–19 ms) or 2 × 4 sums in scalars (17 ms) were slower, and LLVM packed none of their FMAs.

**Threads and threading layers,** on a trial subset (`COV_LOW=1`, rows 0:40: 820 of the 10,011 Gaussian tasks, every stage present), seconds of the covariance (wall), the process's user CPU in brackets:

| Layer | 1 thread | 2 | 4 | 8 |
|---|---|---|---|---|
| tbb | 28.9 (31) | 24.3 (37) | 22.3 (46) | 25.0 (62) |
| omp | 31.3 (37) | 30.0 (59) | 23.4 (81) | 24.6 (153) |
| workqueue | 29.6 (32) | 23.4 (35) | 19.9 (40) | 23.1 (55) |

The same subset took 88.5 s on one thread before the changes. Four threads are fastest under every layer and eight slower (the laptop has 4 cores, 8 hardware threads); at this setting most of what remains is serial Python around the kernels. On the full-accuracy block on four threads, in alternating runs, TBB took 133.9 and 138.6 s and workqueue 137.4 and 140.8 s, within the spread between runs (about 5 s): The layer stays Numba's default (TBB), and `accel.DEFAULT_THREADS` is 4. The shells gain most from the threads; the Gaussian spectra's remaining time is serial Python and NumPy (the FFTLog's FFTs and Mellin coefficients, the radial windows).

**The full covariance,** full accuracy, all 141 rows, four threads (TBB): 242.7 s (CPU 610.9 s user and 8.8 s system, peak 1.81 GB), against 1,414 s on one thread on Nov 13 and the C's 308 s on seven. Stages: Gaussian spectra 85.9 s, geometry 6.9, Gaussian blocks 44.7 (10,011 tasks; 374 s on Nov 13), the observable signal 0.7, before the first shell 3.7, the 672 shells 97.2, SSC and connected 3.6 (before the padding of the Gaussian projection, which saves 19% of its time per call; not rerun). The full covariance on one thread after the changes was not run (about 330–380 s, inferred from the block's stages), nor the C's on one or four threads.

**Equality.** Every output above is identical bit for bit to the code's before the changes: the trial subset on 1, 2, 4, and 8 threads under every layer (12 runs) and after the padding, `COV_LOW=1` with all rows, and the full-accuracy block on one and four threads under both layers; the full covariance's rows 0:10 equal the block before the changes in all four matrices and both signals. `test_kernels.py` runs every case on 1, 4, and 8 threads against the plain loop: all 216 outputs identical on Nov 17, and, in full again on Nov 18 with the kernels of the next section, all 249 outputs identical (15 min 39 s, peak 2.6 GB). The data vectors' path is unchanged but for `accel.py`: The real-space vector and both vectors of `fourier_dv.py` are identical bit for bit to their Nov 14 versions.

**The last bits since Nov 13.** The full covariance is not bit for bit the Nov 13 run's: The largest difference over √(C_ii C_jj) is 3.7e-16 in the Gaussian part, 5.9e-15 in the SSC, 5.3e-14 in the connected part, and 4.0e-16 in the total, far below the 3.3e-7 between the O0 and default C builds, and the mean signals differ only in the γt and w rows (at most 4.1e-17 of the largest signal). The changes above do not cause it: The commit of Nov 14 gives today's bits, identical at `COV_LOW=1` with all rows and on a full-accuracy block of the γt and w rows (128:141), where both differ from the Nov 13 runs as today's code does. The change therefore came between the Nov 13 runs and that commit, most likely the rewrite of [`_translated/lib/gsl.py`](../pycosmolike/_translated/lib/gsl.py) (inferred, not tested; [`docs/checks/real-space.md`](checks/real-space.md), Nov 14: 3.1e-16 at `COV_LOW=1`). Its complex log Gamma, from SciPy, differs from GSL's in the last bits (by up to 3.4e-13 in ln|Γ|; next section) and enters the covariance through the Mellin coefficients of the non-Limber spectra, which only pairs with a lens field use (as the mean signals' differences do), and of the σ² tables, where it moves σ² by about 7e-15 (next section). CAMB's inputs are identical on 1 and 8 threads and on a repeat.

## Nov 18, 2026: the NPY path

Every table on DC1's paths (the n(z) files, the masks, the data vectors, and the covariances) is read by `generic_interface.read_table`; with `PYCOSMOLIKE_IO=npy` it reads a binary copy instead ([`pycosmolike/support/npyio.py`](../pycosmolike/support/npyio.py); the copies in `PYCOSMOLIKE_TABLES`, default `~/.cache/pycosmolike/tables`, named by the reader, a table version, and the text's SHA-256). Only the two covariances take real time to read: the real-space one (159 MB of text) 4.4–5.0 s parsed against 0.05–0.1 s loaded from its copy, the Fourier one (88 MB) 2.7–3.0 s against 0.06 s; the other tables under 1.5 ms. Setup, one thread, on a machine shared with other jobs (indicative): real space 7.1 s on the text path against 2.6–3.5 s, [`fourier_project.py`](../tests/fourier_project.py) 3.9–4.2 s against 1.7 s, `fourier_dv.py`'s whole run 1.6 s against 1.3–1.4 s. `dev/tables_to_npy.py --check` found every copy equal to its parse; `tests/test_npyio.py` found the 7 copies equal and the same errors on both paths for a missing and a malformed file; the real-space vector and both Fourier vectors (`fourier_dv.py`, [`fourier_project.py`](../tests/fourier_project.py)) are equal bit for bit on the two paths. The drivers already wrote NPY or NPZ, so no output changed.

## Nov 18, 2026: the data vectors' remaining loops into kernels

The data vectors' scalar Python loops became Numba kernels inside their files, each beside the plain loop it replaces (run when Numba is off, or when the kernel declines a case it does not cover), and every vector stayed identical bit for bit. Ten kernels and one change:

- **The radial weights at the integration nodes** (`cosmo2D._limber_lens_weights_nb`, `_limber_source_weights_nb`), through new compiled twins of `W_kappa`, `W_source`, `W_mag`, `W_gal`, `g_tomo`, `g_lens`, the IA amplitudes (NO_IA, IA_REDSHIFT_BINNING, IA_REDSHIFT_EVOLUTION), `gb1`, and `gbmag`, replacing about 50,000 scalar calls per real-space vector.
- **The non-Limber χ grids** of w and γt (`_nonlimber_radial_rows_nb`, with the twin `cosmo3D._norm_growfac_all_nb`).
- **P(k, a) at the Limber nodes** (`_limber_p_nodes_nb`, with the twins `_p_zcell_nb`, `_p_read_nb`), replacing 3,264 Python calls per vector.
- **The coarse-to-dense spline reads** of `C_ss_tomo_limber` and `C_gs_tomo_limber` (`_limber_coarse_to_dense_nb`).
- **`set_growth`'s growth rate** (`generic_interface._set_growth_rate_nb`).
- **The non-Limber FFTLog's inverse FFTs in batches** (`fftw.fftw_execute_dft_c2r_rows`, one NumPy `irfft` over the rows of each component; 3,930 calls per vector became 3 per `cfftlog_ells_p2` call). NumPy's batched transforms were equal to its row-by-row ones bit for bit on every size tested (16 sizes from 700 to 3,000 points, batches of 1 to 120 rows).
- **The Legendre sums** (`_legendre_sums_nb`, `_legendre_sums_xipm_nb`) with each block of multipoles transposed to [ℓ][θ], so that the sums of one pair advance together in the innermost loop; each sum still adds its own products in increasing ℓ (69 → 38 ms per ξ± call).
- **The RSD kernel** (`_C_gg_tomo_limber_rsd_nb`) reuses a(χ₀) and the weights there when χ₀ = ℓ/(ℓ/f_K) is the same double as before (about 3 distinct values per node against 150 or 512 multipoles): 122 → 70 ms per vector.
- **The Limber fills** of every pair of a probe in one call (`_limber_fill_interp_rows_nb`): 143 calls per vector became 4.
- **The γt angular grid** built once per call on the Numba path instead of once per unmasked entry (769 times per vector, as the C does; `compute_binning_real_space` is pure).

Not changed: the same loops in two functions outside DC1's vectors (the CMB-lensing cross spectra), left until those paths have inputs and a test. [pyrec](https://github.com/kailicao/pyrec)'s lesson on reference counting (kernels compiled without it where nothing allocates) was tried and gave no measurable gain here (in a microbenchmark of 10⁶ calls, Numba's pruning already keeps the counts out of the loops), so the twins keep passing module state as tuples.

**Checks.** Each kernel was checked on its own, by its cases of `test_kernels.py` and 36 vectors (the real-space vector, `fourier_dv.py`'s spectra, and [`fourier_project.py`](../tests/fourier_project.py)'s vector; `"3ab49b0"` and `"dc1"`; two parameter points, the maximum-likelihood one and the assumed truth; 3 rounds each), every one identical to the vectors computed before the step. Two new cases in `test_kernels.py`: the radial weights' twins (each against its plain function at 600 scale factors, every bin) and `set_growth`. With all ten kernels in place (16:00–16:13 UTC): the whole `test_kernels.py` on one thread, ALL IDENTICAL (823 s, peak 2.2 GB); the 36 vectors on the text path and on the NPY path, all identical. Before that, the covariance at `COV_LOW=1` over all 141 rows (whose Limber spectra go through the changed functions) was identical in all 11 arrays to the low covariance of Nov 17 (35.8 s on one thread).

**Times** (one thread; the second and later vectors of one process, each recomputing every cosmology cache, median; indicative, the machine shared with other jobs):

| Vector | before | after |
| --- | --- | --- |
| Real space, `"3ab49b0"` | 1.51 s | 0.45 s |
| Real space, `"dc1"` | 0.75 s | 0.31 s |
| `fourier_dv.py`, `"3ab49b0"` | 0.69 s | 0.23 s |
| `fourier_dv.py`, `"dc1"` | 0.37 s | 0.12 s |
| [`fourier_project.py`](../tests/fourier_project.py), `"3ab49b0"` | 0.60 s | 0.11 s |
| [`fourier_project.py`](../tests/fourier_project.py), `"dc1"` | 0.41 s | 0.14 s |

The first real-space vector of a process with a warm Numba cache went from 2.17 s to 0.71 s; the setup is unchanged by this step. Of the real-space vector's 0.45–0.55 s, about 0.37 s is now compiled time that follows the C's own operations (an exp and a log10 per P value, a(χ) and W_RSD per node and multipole, sums to ℓ = 100,000), which cannot shrink without changing the bits, and about 0.15 s is Python spread over many calls (cache checks, the FFTLog's set-up, work arrays, about 1,850 per-angle reads of cached tables). None of it is one loop any more; the rest needs restructuring across files, which waits for the classes.

**On a quiet machine** (on Nov 18, one job at a time; the code before the step, alternated with the current code, two processes each, each vector bit for bit as before): the steady state, before and after, in real space 1.00 and 0.41 s (`"dc1"` 0.50 and 0.25 s), `fourier_dv.py` 0.45 and 0.20 s (`"dc1"` 0.26 and 0.13 s), [`fourier_project.py`](../tests/fourier_project.py) 0.36 and 0.09 s (`"dc1"` 0.27 and 0.11 s): 2.0–2.4 times faster, 4.2 times for [`fourier_project.py`](../tests/fourier_project.py)'s default vector. The table above, taken on a busy machine, overstates the code before the step. The whole `test_kernels.py`, all outputs identical, took 721–732 s warm with 1, 4, and 8 threads (peak 1.8 GB): the thread count barely changes it, likely because its plain-Python reference loops run on one thread (not measured). Left in [`fourier_project.py`](../tests/fourier_project.py)'s steady state: 84 calls of `zlib.crc32` take 0.007 s a vector (7% of it), and `zero4d` 0.015–0.020 s a vector under `"dc1"`; candidates, not looked into.

## Dec 3, 2026: the speed measures in both versions

Measured on one node of the Ohio Supercomputer Center's Cardinal cluster (Intel Xeon CPU Max 9470, under Red Hat Enterprise Linux 9; Python 3.13.18, NumPy 2.5.4, Numba 0.68.1 with TBB, and SciPy 1.18.1, as in [`docs/status.md`](status.md)'s "Tested with," and GCC 13.2.0 for the C), not on the laptop of the sections above: The figures here compare with each other and with the C on the same node, not with those above. Every measure keeps the plain loop's operations in its order, and each was tried first on a small part (one call's saved arguments, or rows 0:40 of the covariance) and kept only where the results are the same bits; the plain loops stay as the reference.

**What changed**, in both versions (the classes' [`kernels/`](../pycosmolike/kernels/) and the translation's kernels, the same texts where they are shared):

- *The data vectors:* the RSD clustering kernel in stages over a multipole's nodes (57.7 ms to 22.2 ms a call); the lensing efficiencies' tables with the distance read once a step (8.3 ms to 2.1 ms); the power spectrum's reads and the clustering integrand in passes (the logarithms, then the bilinear reads, then the exponentials); the three Limber sums (gs, ss, gg) and the non-Limber gs sum in two passes ([`docs/conventions.md`](conventions.md), Speed: Sums in two passes; gs 6.3 ms to 3.0 ms a call, ss 6.4 ms to 2.9 ms); the Legendre sums in whole lanes; FFTLog's tables kept between calls, its remaining Python loops in kernels or as slices, its y grid computed once and copied (0.58 ms to 0.04 ms a call), and its forward and inverse transforms batched ([`docs/conventions.md`](conventions.md), Speed: FFTs in batches); in the translation, the setters' element-by-element scans as array comparisons, the Limber nodes in a kernel, and the real-space vector read a pair at a time from its tables (about 1,850 calls a vector before).
- *The covariance:* the Mellin table; the Limber spectra's field windows filled once, in the array's own order (7.0 s to 2.2 s); the pair sums with four pairs advancing together (14.5 s to 4.7 s); the radial snapshot's distances and windows in one kernel (14.0 s to 1.3 s); the Gaussian blocks; the matter shells' power reader and their tree-level averages four pairs at a time (180 ms to 159 ms a call); the halo moments' two large kernels; the real-space operator and its recurrence coefficients in kernels; the non-Limber FFTLog's shared factors once per multipole (13.5 s to 10.7 s); the finiteness scan in chunks over threads; the Python copies and checks around the kernels as slices and array tests.
- `tests/dv_bench.py`, the steady data vector's benchmark, and new cases of `tests/test_kernels.py` for the new kernels.

**Times** (one thread unless said; the data vectors the median steady vector after the first in one process; single runs of the covariance at full accuracy):

| | The C | Before the measures | After |
|---|---|---|---|
| Real-space vector, the classes | 0.336 s | 0.46 s | 0.233 s |
| Real-space vector, the translation | 0.336 s | 0.501 s | 0.259 s |
| Covariance, one thread | 279.1 s | 367 s | 209.5 s |
| Covariance, four threads | 88.6 s | 160.0 s | 71.6 s |

(The C: its default build, [`docs/checks/noise-floor.md`](checks/noise-floor.md), on one thread, and on four in the last row.)

**What bounds the rest.** A real-space vector of the classes spends 0.198 s of its 0.231 s in kernels (a profiled run; the table's 0.233 s is the benchmark's median; cProfile counts a kernel's time as its Python caller's), most of it in sums that keep the C's order and are already in vector instructions (the Legendre sums, the RSD kernel, the power reads, and the fill), and 19 ms in NumPy's FFT. In the covariance the largest kernels call the C library's `exp`, `log`, and `sin` once per element; NumPy's own `exp` is about five times as fast, but not the same bits. Tried and not kept, for no gain or for other bits: the Legendre sums in groups or with local sums; the power rows in passes inside the shells' kernel; the interpolation fill with gathered work rows; FFTLog's phase loop eight rows at a time; SciPy's FFT ([`docs/conventions.md`](conventions.md), Speed: FFTs in batches).

**Checks.** After the last measures: both versions' six DC1 vectors (real space and Fourier space, `"3ab49b0"` and `"dc1"`) identical bit for bit to the references of Nov 20, 2026; the full `tests/test_kernels.py` on 1 and 4 threads, 232 outputs identical; the covariance at low accuracy through the translation's path, `Covariance` without a model, `covariance_from_forecast`, and after `activate()`, and at full accuracy through the translation's path on 1 and 4 threads and through `covariance_from_forecast`, each 11 arrays identical to the reference.

## Dec 8, 2026: the Fourier vector, the first call on an empty cache, peak memory, and the Fourier covariance

Measured on one node of the same cluster (Intel Xeon CPU Max 9470), on the package as committed on `main` with the documentation changes of the same night, one process at a time on one thread (`OMP_NUM_THREADS`, `NUMBA_NUM_THREADS`, and `PYCOSMOLIKE_THREADS` at 1), the node shared with other users' jobs: Its load average (one minute) is given for each run. The peak memory is the process's maximum resident set size (`/usr/bin/time -v`). Every vector and covariance below was identical, bit for bit, to its frozen reference ([`tests/references/`](../tests/references/)); the full Fourier covariance has none, and was checked only to be finite.

| Run | Load | Setup | First vector | Steady vector | Peak memory |
|---|---|---|---|---|---|
| Real-space vector ([`tests/bench.py`](../tests/bench.py)), Numba's cache warm | 82 | 6.55 s | 0.61 s | 0.230 s | 0.91 GB |
| The same, Numba's cache empty | 81 | 7.50 s | 20.4 s | 0.234 s | 0.93 GB |
| Fourier vector, Limber gs and gg ([`tests/bench_fourier.py`](../tests/bench_fourier.py), `1 1`), cache warm | 82 | 3.71 s | 0.24 s | 0.011 s | 0.45 GB |
| The same, cache empty | 81 | 4.17 s | 8.98 s | 0.011 s | 0.47 GB |
| Fourier vector, non-Limber gs and gg (`0 0`), cache warm | 15 | 4.25 s | 1.37 s | 0.025 s | 0.45 GB |

(The steady vector is the median of nine, or three on an empty cache, each recomputing every cosmology cache. The setup includes the package's import. The first non-Limber vector compiled the non-Limber kernels, which the cache held only from the Limber runs.)

The covariance, one run each (the times include the setup):

| Run | Load | Time | Peak memory |
|---|---|---|---|
| Real space, full accuracy (`tests/test_references.py covariance`) | 40 | 189 s | 1.81 GB |
| Fourier space (E-mode bands), low accuracy (`COV_LOW=1 ... covariance-fourier`) | 69 | 43 s | 0.65 GB |
| Fourier space, full accuracy (1575 × 1575) | 6 | 83 s | 0.74 GB |

**What it shows.** On an empty cache, the first vector of a process takes about 20 s in real space and 9 s in Fourier space, compiling the kernels it calls; Numba then caches them (in `NUMBA_CACHE_DIR` if it is set, else beside the package's files where it can write, else in a cache folder of the user's), and a later process's first vector takes 0.6 s and 0.24 s. The steady real-space vector, 0.230 s, is the figure of Dec 3, 2026, on a busier node. A process computing vectors needs under 1 GB; the full real-space covariance 1.8 GB.

**A warm-up from signatures alone** ([`dev/numba_warm.py`](../dev/numba_warm.py)). Numba compiles a kernel for its arguments' types, not their values, so the kernels can be compiled before any input is read once their signatures are known. One DC1 real-space vector records them (38 kernels, 42 signatures); compiled from those signatures into an empty cache, with no inputs, they took 22.2 s in one process and 7.7 s split over eight (load about 5), after which a fresh process's first vector took 0.60 s instead of 20.7 s, with the same χ². The signatures must be kept as Numba's type objects: Read back from their text form, they compiled to other types, and the first vector after such a warm-up still took 20 s. Not in the package: The signatures file is tied to the Numba version that wrote it, and a warm-up would need one for each set of paths (real space, Fourier space, each model option) a user runs.

## Dec 16, 2026: the covariance's time by term

The matter-shell stage of the covariance (`Covariance._matter_tables`) now times each term apart, in `compute()`'s `stages_s`: `matter_halo_moments` (the halo-mass moments and linear power both terms share), `matter_trispectrum_connected` (the tree-level angular averages, the halo trispectrum, and its projection on the compressed operators), `matter_response_super_sample` (the moments at the shifted wavenumbers, the response, and its projection), and `matter_mask_power` (the footprint modes' linear power); the projection stage, likewise, as `ssc_projection` and `connected_projection`. The figures are unchanged bit for bit. DC1's real-space covariance at full accuracy, at the maximum-likelihood point, one thread of a cluster node, two processes run side by side with other jobs on the node:

| Stage | Seconds (two runs) | Share |
|---|---|---|
| The spectra of every pair of fields (Gaussian part's, with non-Limber) | 29.8, 27.5 | 14% |
| The angular operators and the footprint | 3.4, 3.7 | 2% |
| The Gaussian part | 47.2, 40.7 | 22% |
| The halo moments both non-Gaussian terms share | 12.7, 12.7 | 6% |
| The connected part's trispectrum | 95.0, 93.3 | 48% |
| The super-sample part's response | 9.2, 9.0 | 5% |
| The footprint modes' power | 0.8, 0.9 | 0.4% |
| The super-sample and connected projections | 1.7 + 0.7, 1.8 + 0.7 | 1% |
| Total | 201.3, 191.0 | |

So the connected part costs about ten times the super-sample part: a covariance without the connected part would take about half the time. At low accuracy (21 s in all) the split is 3.5 s shared, 6.7 s connected, and 3.3 s super-sample.

**The matter tables kept between points.** The three matter stages (the halo moments, the connected trispectrum, and the super-sample response, 114 s of the 191 to 201 s above) depend on the cosmology alone, so `covariance_at` now keeps them while the cosmology and the settings stay: A point moved in its nuisance parameters takes 144.7 s on one thread at full accuracy against 265.3 s for a fresh covariance of the data vector's model (with RSD and its non-Limber projections), and 11.5 s against 18.4 s at low accuracy, bit for bit the fresh one ([`docs/checks/covariance.md`](checks/covariance.md), At any point).

**The sums over multipoles on nodes** (an option, the setting `gaussian_nodes`, real space). The Gaussian blocks sum, for each pair of rows and bins, the product of two angular operators and a harmonic weight over every multipole up to 100,000 at full accuracy; the weight, (2ℓ + 1) G(ℓ) for the products of spectra G, is smooth in ℓ. Under the option the spectra are computed at nodes only (every multipole up to 300 and up to the non-Limber cutoff, then 400 a decade, log-spaced), and each sum reads them through cubic Lagrange weights in ln(ℓ + 1/2), computed once from the operators and kept with them; the mean signals use the same weights. The covariance of the data vector's model (with RSD) at DC1's maximum-likelihood point, on 8 threads, against the exact sums:

| | Spectra | Gaussian blocks | Largest difference, of sqrt(C_ii C_jj) | χ² of 1,000 draws (about 2,114) moved by |
|---|---|---|---|---|
| Low accuracy, exact | 9.0 s | 0.23 s | | |
| Low accuracy, nodes (754 of 4,095 multipoles) | 8.1 s | 0.10 s | 2.0e-7 | 1.8e-5 |
| Full accuracy, exact | 57.2 s | 5.34 s | | |
| Full accuracy, nodes (1,799 of 99,999) | 29.7 s | 0.56 s | 2.7e-7 | 2.0e-5 |

With 200 nodes a decade the full-accuracy difference is 5.9e-7 (χ² 4.1e-5), with 100 it is 8.0e-7 in the Gaussian part alone (χ² 1.9e-4); the error falls as the fourth power of the nodes' spacing down to about 1e-7, the spectra's own smoothness, and with every multipole a node the sums are the exact ones to 4e-15 ([`tests/cov_nodes.py`](../tests/cov_nodes.py)). The spectra keep most of their time, which is the non-Limber and RSD terms below the cutoff, at every multipole there. The χ² moves by about the C's own spread between its builds (1.6e-5 at full accuracy, [`docs/checks/covariance.md`](checks/covariance.md)), so the option is offered, not the default.

## Dec 17, 2026: the real-space vector in the classes, within the tolerance

Under the rule of Dec 3, 2026 (`main`'s results within a tolerance taken from the C's spread across compilers, the translation and `legacy` bit for bit), two measures in the classes alone. [`dev/kernel_times.py`](../dev/kernel_times.py) found the Legendre sums (60 ms of a 230 ms vector), the RSD kernel (30 ms), the power reads at the Limber nodes (25 ms), and the fills (21 ms) the largest.

- **The sums over multipoles as BLAS products** (`TwoPoint.xi_pm`, `TwoPoint._legendre_sums`): w and γt as C_ℓ times the kernels' transpose, ξ± as EE and BB times [G⁺; G⁻] (the C forms EE ± BB first). Where the B-mode spectra are exactly zero (their table and their part below `LMIN_TAB`, as under NLA; the fill interpolates the table linearly, so it would write zeros), their fill and products are skipped. On a vector's own arrays, w and γt take 11 ms instead of 25, ξ± 10 instead of 28, at 6e-14 of a sum. Interleaved partial sums in a kernel, a fixed order, were slower than the kernel itself, so BLAS it is. Its bits are OpenBLAS's (0.3.34 here, the same on 1, 4, and 16 threads): Another BLAS or CPU may give other bits within the tolerance ([`tests/test_references.py`](../tests/test_references.py), its docstring).
- **One logarithm per multipole and one per node** (`_limber_p_nodes_nb`'s `split_log`, which the classes pass): log10 k = log10(ℓ + ½) − log10(f_K c/H0), in place of a logarithm of each ratio. The power reads take 14 ms instead of 24, at 3e-15 of the power (up to 5e-13 far beyond the table's k, where the linear extrapolation's terms cancel). The translation keeps its logarithms.

**Times** ([`tests/bench.py`](../tests/bench.py), the median of nine steady vectors, three runs of each tree alternated on a shared node, one thread): 0.228 s before (105587f) and 0.176 s after, 1.30 times as fast; the first vector on a warm cache 0.56 s and 0.51 s.

**Checks.** Against the translation's frozen vectors: Δχ² at most 5.5e-21 in real space (2.6e-20 with the HOD's galaxy spectra), inside the C builds' spread of 2.8e-20, and at most 2.3e-24 in Fourier space, whose Limber spectra read the same power; the largest difference 1.5e-11 of an error bar. The frozen references are refrozen (`REFREEZE=1`: the vectors, `hod-gx`, `real-halo-ia`, and `vectors-dc1`, whose Fourier vector did not change). The covariance's 36 hashes at low accuracy, real and Fourier space, are unchanged. DC1's χ² at its maximum-likelihood point moves by 3.4e-12.

**The option sweep** ([`dev/sweep.py`](../dev/sweep.py), its TATT cases and the higher-derivative bias's, against the run of Dec 8, 2026 and the translation's runs on `legacy`): every TATT case within the tolerance (the translation's: Δχ² at most 6.7e-21), so the B-mode path matches the translation where its spectra are nonzero; `test_references.py real-tatt` now keeps one such vector. The six real-space cases with the bias b_k (`b2bk`) move by Δχ² 2.2e-11 to 2.4e-11, beyond the absolute tolerance, from the power's change of 3e-15: Their term b_k k² P, in CosmoLike's units of k (c/H0), puts the vector at χ² 3.7e16 from DC1's data, where 4.2e-14 of its largest entry, the change here, is 2e-11 in Δχ² (5e-28 of the χ²). The tolerance in Δχ² holds near the data; on these cases the change is at the level of rounding, so the logarithms stay split.

**What bounds the rest.** The RSD kernel (30 ms), a chain of table reads in the plain loop's operations; NumPy's FFT (19 ms in 44 calls); FFTLog's phases (11 ms), which follow the distance grid and so the cosmology.

## Dec 22, 2026: TATT alignments

A profile of a TATT model found plain Python loops that no NLA model runs, in three places. Each is a Numba kernel now, with the loop's operations in its order. One node of the cluster; the vectors on one thread, the covariances on 4 (low accuracy) or 5 (full):

| What | before | with the kernels |
|---|---|---|
| Real-space vector, a new cosmology / new nuisance parameters alone | 3.0 s / 1.06 s | 0.57 s / 0.29 s |
| Fourier-space vector, the same | 2.0 s / 0.10 s | 0.24 s / 0.03 s |
| Real-space covariance, low accuracy | 1,728 s | 45 s |
| Real-space covariance, full accuracy | not finished in 36 minutes (4 threads) | 125 s |
| Fourier-space covariance, full accuracy | not finished in 36 minutes (4 threads) | 57 s |

- **FAST-PT's tensor transform** (`J_abJ1J2Jk`), run once a cosmology: the bias, the window, and the products between its FFTs ([`kernels/fastpt.py`](../pycosmolike/kernels/fastpt.py)). Its table is the same bytes.
- **Galaxy-galaxy lensing's one-loop rows** at the Limber nodes, and with them the power's reads by the kernel that NLA uses. The vectors move by 1e-17 of their largest entry, and the frozen TATT vector stays at Δχ² 5.3e-21 from the translation's.
- **The covariance's terms beyond NLA** (`tatt_spectra_cov`): every part of the covariance is the same bytes, in both spaces ([`tests/cov_tatt.py`](../tests/cov_tatt.py)).

## Dec 22, 2026: the core's terms beside the package's

The C (cocoa-cosmolike-core 3ab49b0 with cocoa_roman_real 0559522, `build_c.sh`'s default build, GCC 13.2) and the classes of `main`, each on one thread, run side by side on a cluster node that other single-thread jobs kept busy: Both are slower than on a quiet node (the C's vector takes 0.336 s there and its covariance 279 s), so the ratios are the result. The package's side is [`dev/term_times.py`](../dev/term_times.py), the C's `tools/term_times.py` on the branch `legacy`, whose checkouts and builds it needs.

DC1's real-space vector, with every cosmology table recomputed at each vector; the least of three runs of 8 and 12 vectors:

| Term, with the tables it needs first | The C | The package | Ratio |
|---|---|---|---|
| The point's cosmology and nuisance parameters | 19 ms | 5 ms | 3.6 |
| ξ±, with the Limber spectra of shear | 43 ms | 23 ms | 1.9 |
| γt, with its Limber and non-Limber spectra | 130 ms | 80 ms | 1.6 |
| w, with its Limber, non-Limber, and RSD spectra | 157 ms | 77 ms | 2.1 |
| The vector, in one | 370 ms | 202 ms | 1.8 |

The real-space covariance at full accuracy, with the C's own model (`covariance_from_forecast`); two runs each:

| Term | The C | The package | Ratio of the means |
|---|---|---|---|
| The spectra of every pair of fields (non-Limber: 18 and 19 s of the C's) | 71.7, 50.0 s | 30.8, 39.4 s | 1.7 |
| The Gaussian blocks | 64.0, 55.9 s | 50.8, 45.6 s | 1.2 |
| The halo moments, of the shared stage and at the response's shifted wavenumbers | 35.9, 40.0 s | 21.7, 23.1 s | 1.7 |
| The connected part's matter trispectrum (its tree-level averages) | 153.0, 174.2 s | 91.1, 100.4 s | 1.7 |
| The projections of both non-Gaussian parts | 1.4, 1.5 s | 2.5, 2.7 s | 0.6 |
| In all | 330.1, 326.5 s | 202.3, 216.7 s | 1.6 |

No large term is slower than the C's. The connected part's tree-level averages are the largest in both, about half of the time.
