# The covariance

## The current result

DC1's covariance at low and at full accuracy is a frozen reference of `tests/test_references.py`, kept as the SHA-256 of each array's bytes: The classes give it bit for bit. The classes agree with the translation within: the covariance's elements within 5e-4 relative, its effect on a χ² within 3e-5, and its Gaussian part within 1e-12; with the vectorized exponential, the covariance's Gaussian and super-sample parts the same bytes, the connected part's largest relative difference 1.0e-13, the effect on a χ² 3.8e-9 (`docs/checks/real-space.md`, Dec 3, 2026). Against the C, the Python–C gaps are within the spread of the C's own builds for the covariance at full accuracy, Gaussian and non-Gaussian, in every block; at the coarse setting the covariance differs by up to about three times the spread. The covariance in Fourier space (the E-mode bands) is a frozen reference at low accuracy; the classes give the translation's connected part to 3e-17 of its largest entry (the total to 3e-19), its Gaussian and super-sample parts the same bytes, and differ from the C by about the spread of the C's builds at low accuracy and by up to six to seven times it at full accuracy on the non-Gaussian diagonal, from one radial shell where the C's extrapolation of the halo-model integral I11 depends on rounding; a χ² of about 1,571 moves by at most 1.3e-4 (8e-8 of its value), against 1.6e-5 between the C's builds (The covariance in Fourier space, below).

## The covariance

The core's own covariance (the Roman adapter and `cosmolike_notebook_utils.covariance`, `cov_run.py`) with the challenge's survey: 2415 deg², 41.3 galaxies per arcmin² split over 8 bins, σ_e = 0.26 per component, the ML biases and cosmology, massless neutrinos (the forecast allows no other). 308 s on 7 threads (default build).

**C builds** (full 2115 × 2115 matrix; diagonal, kept entries, max |frac|):

| Comparison | part | ξ+ | ξ− | γt | w |
|---|---|---|---|---|---|
| nofma vs default | Gaussian | 5.6e-15 | 5.3e-15 | 3.8e-15 | 1.8e-15 |
| nofma vs default | non-Gaussian (SSC + connected) | 1.9e-7 | 2.2e-7 | 2.0e-6 | 5.4e-5 |
| nofma vs default | total | 2.0e-8 | 2.0e-8 | 2.1e-7 | 3.3e-7 |
| O0 vs default | Gaussian | 2.6e-13 | 2.0e-13 | 2.4e-13 | 2.5e-14 |
| O0 vs default | non-Gaussian (SSC + connected) | 1.7e-7 | 1.9e-7 | 1.9e-6 | 5.2e-5 |
| O0 vs default | total | 1.9e-8 | 1.7e-8 | 2.0e-7 | 3.3e-7 |

Over the whole kept matrix, max |ΔC_ij| / √(C_ii C_jj) = 3.3e-7 for both. The O0 build takes 1583 s. Between compiler builds, the non-Gaussian parts differ by 1e-7 to 5e-5 (diagonal, max |frac|), against about 1e-13 or less in the Gaussian parts; the cause was not studied. The same build gives identical results on different thread counts.

**Against the challenge's CosmoCov file.** Not a reproduction: The core's forecast is a different model (its README: massless neutrinos, zero-IA Limber SSC and connected parts, a spherical-cap footprint), and CosmoCov's survey inputs beyond the challenge's README (the σ_e convention, the lens density) are not known here. With that, the ratios C / CosmoCov of the diagonal, kept entries, percentiles 5 / 50 / 95: ξ+ total 0.70 / 0.79 / 0.91; ξ− 0.59 / 0.86 / 0.99; γt 0.71 / 1.02 / 2.14; w 0.96 / 1.87 / 10.8; the non-Gaussian parts of γt and w differ in sign.

**pycosmolike, before the kernels.** The whole covariance was impractical in pure Python (on one observable, more than 10 minutes in one early stage, the all-pairs Limber spectra, which the C does in 26 s on 8 threads). Its Gaussian chain was first tested kernel by kernel on small synthetic inputs (`cov_kernels.py`, on the branch `legacy`):

| Kernel | entries | pycosmolike vs default | pycosmolike vs O0 | O0 vs default (floor) | fastmath vs default |
|---|---|---|---|---|---|
| quadrature rule (64 nodes) | 128 | identical | identical | identical | identical |
| real-space operators, ℓ ≤ 2000 | 120060 | identical | 9.2e-13 | 9.2e-13 | 5.7e-16 |
| cap-mask pair areas | 15 | identical | 8.4e-17 | 8.4e-17 | 8.4e-17 |
| Wick product | 1999 | identical | identical | identical | 3.0e-17 |
| projected ξ+ × ξ− block | 225 | identical | 8.4e-13 | 8.4e-13 | 3.4e-16 |

(max |Δ| over the array's largest |value|; nofma equals default bit for bit on every kernel.) Here pycosmolike matches the FMA build, because `simde.py` rounds a fused multiply-add once, as the hardware does; the O0 build, without `-march=native`, emulates it with two roundings.

### pycosmolike's full covariance, with the Numba kernels

With the kernels (`test_kernels.py`: each identical bit for bit to its plain loop on the cases tested), the whole covariance runs in Python. At the coarse setting (`COV_LOW=1`: ℓ ≤ 4096, 31 non-Gaussian intervals), on the diagonal, kept entries, max |frac| (ξ+ / ξ− / γt / w), and over the whole kept matrix, max |ΔC_ij| / √(C_ii C_jj):

| Comparison | Gaussian | non-Gaussian | whole matrix |
|---|---|---|---|
| pycosmolike vs default | 5.3e-15 / 6.2e-15 / 8.6e-15 / 6.0e-15 | 1.8e-7 / 2.1e-7 / 1.8e-6 / 1.9e-5 | 2.2e-7 |
| pycosmolike vs O0 | 2.3e-13 / 1.9e-13 / 2.9e-13 / 2.1e-14 | 2.8e-7 / 2.7e-7 / 2.8e-6 / 3.6e-5 | 2.4e-7 |
| O0 vs default (floor) | 2.3e-13 / 1.9e-13 / 2.9e-13 / 2.4e-14 | 4.1e-7 / 1.5e-7 / 2.9e-6 / 1.7e-5 | 7.1e-8 |

At this setting the Python–C differences are not all within the C builds' spread: The Gaussian parts are, but the whole matrix differs by 2.2e-7 and 2.4e-7, against 7.1e-8 between the two C builds, and the non-Gaussian diagonal by 2.1e-7 and 2.7e-7 in ξ−, against 1.5e-7, and by 1.9e-5 and 3.6e-5 in w, against 1.7e-5; that is, within about three times the spread. The Python takes 213 s on one thread (the C 43 s on four).

**At full accuracy** (the settings of the C runs above), the Python run with the Numba kernels takes 1,414 s on one thread (the C references are `out/cov_c-default_real_ml.npz` and `cov_c-O0_real_ml.npz`). Compared with `cov_compare.py` over the mask's entries: the Gaussian diagonal (max / median fractional), the non-Gaussian diagonal (likewise), and the whole matrix in units of $\sqrt{C_{ii}C_{jj}}$ (max / median).

| Comparison | Block | Gaussian diag. | Non-Gaussian diag. | Total |
|---|---|---|---|---|
| pycosmolike vs default | ξ+ | 5.6e-15 / 5.6e-16 | 1.5e-7 / 7.4e-9 | 9.6e-9 / 5.2e-10 |
| | ξ− | 5.3e-15 / 2.2e-16 | 1.5e-7 / 1.9e-9 | 1.1e-8 / 2.7e-10 |
| | γt | 1.2e-14 / 2.4e-15 | 1.1e-6 / 2.2e-10 | 1.0e-7 / 4.6e-14 |
| | w | 8.1e-15 / 1.9e-15 | 4.0e-5 / 6.8e-11 | 1.4e-7 / 4.1e-13 |
| pycosmolike vs O0 | ξ+ | 2.6e-13 / 1.8e-14 | 9.3e-8 / 3.6e-9 | 1.1e-8 / 2.2e-10 |
| | ξ− | 2.0e-13 / 3.2e-14 | 1.4e-7 / 4.8e-9 | 1.8e-8 / 4.6e-10 |
| | γt | 2.4e-13 / 5.3e-15 | 9.2e-7 / 1.7e-10 | 1.2e-7 / 1.4e-13 |
| | w | 2.6e-14 / 1.6e-15 | 1.2e-5 / 2.8e-11 | 2.0e-7 / 2.3e-13 |
| O0 vs default (the floor) | ξ+ | 2.6e-13 / 1.9e-14 | 1.7e-7 / 9.4e-9 | 1.9e-8 / 4.6e-10 |
| | ξ− | 2.0e-13 / 3.1e-14 | 1.9e-7 / 6.2e-9 | 1.7e-8 / 7.2e-10 |
| | γt | 2.4e-13 / 3.6e-15 | 1.9e-6 / 2.5e-10 | 2.0e-7 / 1.3e-13 |
| | w | 2.5e-14 / 1.3e-15 | 5.2e-5 / 1.1e-10 | 3.3e-7 / 4.5e-13 |

Whole matrix, max over all entries: pycosmolike vs default 1.35e-7, vs O0 1.96e-7; O0 vs default 3.30e-7. Every Python–C difference is within the spread between the two C builds, in every block: rounding, not a translation error.

## The covariance in Fourier space

The covariance of DC1's E-mode bands (15 logarithmic bands from ℓ = 30 to 4000, `Covariance.compute(space="fourier")`), the forecast's survey and model as in real space, with the band operator (2ℓ+1)/N_band of `operators_cov.c`'s `bandpower_operator_cov` (`_translated/cosmolike/covariances/operators_cov.py`). The C runs through the core's own forecast (`compute_forecast` with `space="fourier"`), each build on one thread. All 1,575 rows and columns (the shear, galaxy-galaxy lensing, and clustering blocks; no mask); on the diagonal, max |frac| per probe, and over the whole matrix, max |ΔC_ij| / √(C_ii C_jj):

**At the coarse setting** (`COV_LOW=1`; on one thread, beside other runs: the C 21 s, the classes 43 s):

| Comparison | part | shear | galaxy-galaxy lensing | clustering |
|---|---|---|---|---|
| pycosmolike vs default | Gaussian | 5.6e-15 | 1.8e-14 | 2.5e-14 |
| | non-Gaussian | 1.3e-7 | 1.2e-6 | 1.8e-6 |
| | total | 3.4e-8 | 2.7e-7 | 5.0e-7 |
| nofma vs default | non-Gaussian | 1.3e-7 | 6.7e-7 | 5.7e-7 |
| | total | 3.4e-8 | 2.6e-7 | 4.6e-7 |
| O0 vs default | non-Gaussian | 1.3e-7 | 6.7e-7 | 5.7e-7 |
| | total | 3.4e-8 | 2.6e-7 | 4.6e-7 |
| fastmath vs default | non-Gaussian | 1.3e-7 | 7.0e-7 | 6.1e-7 |
| | total | 3.6e-8 | 2.7e-7 | 5.0e-7 |

Whole matrix: pycosmolike vs default 5.0e-7; nofma and O0 4.6e-7, fastmath 5.0e-7. The builds' Gaussian parts differ by 7e-16 to 8e-15. So the whole matrix is within the spread and the non-Gaussian diagonal within about three times it (as that diagonal is in real space at this setting), and the Gaussian parts agree to rounding (the Python's by up to 2.5e-14), a few times the builds' own spread.

**At full accuracy** (beside other runs: the C 115 s, its O0 build 733 s, the classes 82 s):

| Comparison | part | shear | galaxy-galaxy lensing | clustering |
|---|---|---|---|---|
| pycosmolike vs default | Gaussian | 5.8e-15 | 3.4e-14 | 5.1e-14 |
| | non-Gaussian | 2.5e-6 | 3.2e-5 | 4.2e-5 |
| | total | 1.2e-7 | 6.2e-7 | 2.0e-6 |
| nofma vs default | non-Gaussian | 3.8e-7 | 5.1e-6 | 6.9e-6 |
| | total | 5.6e-8 | 4.0e-7 | 7.7e-7 |
| O0 vs default | non-Gaussian | 3.6e-7 | 4.9e-6 | 6.8e-6 |
| | total | 6.4e-8 | 4.6e-7 | 8.9e-7 |
| fastmath vs default | non-Gaussian | 3.1e-7 | 2.8e-6 | 3.6e-6 |
| | total | 3.6e-8 | 2.6e-7 | 5.1e-7 |

Whole matrix: pycosmolike vs default 2.0e-6, against 5.1e-7 to 8.9e-7 between the builds. Here the non-Gaussian diagonal differs by six to seven times the builds' spread and the whole matrix by about twice it; the translation gives the same figures to the digits shown (at the coarse setting, the classes agree with it to 3e-17 of the connected part's largest entry, the Gaussian and super-sample parts the same bytes), so the difference is the translation's, not the classes'. Its cause is one radial shell of the 672, shell 443 (a = 0.674), where the halo-model integral I11 (one profile, one bias), which the C extrapolates with Wynn's epsilon algorithm (`halo_wynn_cov`, `cosmolike/covariances/halo_cov.c`), depends on rounding in its partial sums: There, I11's largest relative difference from the O0 build is 1.2e-8 for nofma, 1.1e-4 for the default build, 7.0e-5 for fastmath, and 6.9e-4 for the translation, the largest at the same k in every run, while on the other shells traced (0 to 103, 328 to 335, 440 to 447, and 600 to 607) the translation agrees with the O0 build to 6e-9 or better. The C's comment on the function describes the case: "A growing correction can signal a pole in the extrapolation: then a tiny change in a partial sum produces a large change in I11." Over the whole run, the projected trispectrum that enters the connected part agrees with nofma's to 6e-8 of its diagonal on every shell but 443 (5.4e-3) and 671 (1.1e-7). So the difference is the size the C's method gives to rounding at that shell, not a translation error; a change that removed it (another order of the extrapolation, or another threshold of its guard) would depart from the C, and is not made. On a χ² (1,000 draws from the C's covariance, χ² about 1,571), the classes' covariance moves it by at most 1.3e-4 (8e-8 relative), against at most 1.6e-5 between the builds; at the coarse setting, 1.3e-5 against 9e-6 to 1.4e-5.

**Against the challenge's CosmoCov file** (`data_challenge1_fourier_medium/cov_dc1`, 1590 × 1590, at full accuracy; its rows matched by probe and bins, the pair (6, 0) of galaxy-galaxy lensing left out as DC1's forecast leaves it out). The bands are the same (the file's band centers are the arithmetic means of the band edges, where the forecast gives a mode-weighted center: 36.0 against 35.1 for the first band). As in real space, not a reproduction (a different model and unknown survey inputs). The ratios forecast / CosmoCov of the diagonal, percentiles 5 / 50 / 95: shear Gaussian 0.47 / 0.57 / 0.72, total 0.50 / 0.64 / 0.73; galaxy-galaxy lensing total 0.54 / 0.79 / 1.70; clustering total 0.53 / 1.24 / 6.37; the non-Gaussian parts of galaxy-galaxy lensing and clustering 4.1 / 20 / 301 and 5.0 / 23 / 218 times CosmoCov's, of the same sign.

## Nov 19, 2026: the covariance's inverse kept on the NPY path

With the tables read from their binary copies, most of the real-space setup was linear algebra on DC1's masked covariance (2115 × 2115). Measured in a warm setup on the NPY path (one thread; two runs, on a machine shared with other jobs): 2.6–3.0 s in all, of which the imports 0.44–0.49 s, the table reads 0.04–0.09 s, the eigenvalue check of the correlation matrix 0.47–0.55 s, the solve 0.63–0.77 s, the residual check about 0.46–0.48 s (timed apart, on the same matrices), and the rest (the other setup calls, the covariance's fill, and the masking loops) about 0.6 s. On the NPY path, `IP_set_inv_cov` now keeps the inverse it computes in the tables folder once these checks have passed, keyed on the masked covariance's bytes and on the linear algebra (`docs/conventions.md`, The NPY path), and a later setup loads it instead: Hashing the masked covariance takes 0.04–0.05 s and loading the copy (35.8 MB in real space, 20.2 MB in Fourier space) 0.06 s. The key includes the BLAS's thread settings because the solve's bits depend on them: With MKL, the inverse correlation matrix on one thread differs from the one on two threads by up to 2.3e-10 and from the one on four by up to 2.8e-10, and the eigenvalues differ too. The cluster interface's `IPCluster_set_inv_cov` inverts the same way but is not on DC1's paths, and is unchanged.

**Times** (warm setup, one thread, the code before and after alternated, two processes each; indicative, the machine shared with other jobs): real space 3.00 and 2.64 s before, 1.22 and 1.15 s after; `fourier_project.py` 1.63 and 1.84 s before, 0.96 and 0.93 s after.

**Checks.** `tests/test_npyio.py` (on the branch `legacy`) has a new part, on DC1's real-space covariance in a fresh tables folder: The kept inverse is equal bit for bit to the one computed from the same masked covariance; the first setup on the NPY path solves and writes the copy, the second loads it without solving; the masked and squeezed covariance and inverse are the same bit for bit on the text path and on both; a changed mask and a changed covariance each miss; a copy cut short, one with an altered byte, and a missing one are each computed again and rewritten, with the same matrices. All equal, together with the earlier parts. The 36 vectors of Nov 18 (real space, `fourier_dv.py`, and `fourier_project.py`; `"3ab49b0"` and `"dc1"`; two parameter points; 3 rounds each) on the text path, on the NPY path with an empty tables folder, and again with the folder filled are all identical to the vectors before Nov 18's step, and the 24 χ² values of the real-space and `fourier_project.py` vectors (from the interface's `compute_chi2`) are identical on the three paths.
