# Results of the differential tests

Run on Nov 13, 2026, on a 4-core laptop (Intel Core i7-1165G7, under WSL2; GCC 13.3, `-march=native`; Python 3.13, NumPy 2.5.4, Numba 0.68.1; CAMB 2.0.5), at the Roman data challenge's (DC1) maximum-likelihood points from the Fisher paper (Cao et al. 2026; `params/dc1_*_ml.json`). The commands are in `README.md`, and the folders named below (the C builds, the challenge's data, the saved outputs) are in the build folder outside the repository that `README.md` describes. The timings are single runs, some concurrent with other runs: They show the scale, not benchmarks.

Fractional differences |a/b − 1| over the entries the challenge's mask keeps (real space: 540 ξ+, 540 ξ−, 769 γt, 101 w; Fourier space: 540 C_EE, 868 C_gs, 120 C_gg), as maximum / median. Each per-block Δχ² is computed under that block's own sub-covariance, so the blocks' values do not add up to the total; the difference is the cross terms between blocks.

## The C builds

All four compile the same sources as the Roman project's Makefile, with:

| Build | Flags |
|---|---|
| default | the Makefile's: `-O3 -march=native -flto=auto`, strict IEEE options, OpenMP; GCC fuses multiply-adds (`-ffp-contract=fast`) |
| nofma | default with `-ffp-contract=off` |
| O0 | `-O0 -ffp-contract=off`, OpenMP: no fused multiply-adds, no vectorized sums |
| fastmath | `-O3 -march=native -ffast-math`: deliberately reordered, not a valid build |

## Real space, the data vector

| Comparison | ξ+ | ξ− | γt | w |
|---|---|---|---|---|
| nofma vs default (floor) | 4.8e-13 / 1.2e-14 | 3.7e-13 / 6.7e-15 | 2.3e-12 / 5.3e-15 | 2.0e-14 / 3.3e-16 |
| O0 vs default (floor) | 4.8e-13 / 1.9e-14 | 3.8e-13 / 1.8e-14 | 2.3e-12 / 1.5e-14 | 4.6e-14 / 1.0e-14 |
| fastmath vs default (reordered) | 5.6e-13 / 1.2e-14 | 1.6e-12 / 1.2e-14 | 4.6e-11 / 8.9e-16 | 4.4e-14 / 3.1e-15 |
| default, 1 thread vs 4 | 0 | 0 | 0 | 0 |
| O0 vs nofma (no fused multiply-adds in either) | 6.9e-14 / 1.0e-14 | 7.0e-14 / 1.0e-14 | 6.2e-14 / 1.1e-14 | 4.6e-14 / 1.0e-14 |
| **pycosmolike vs O0** | 4.4e-16 / 0 | 2.2e-16 / 0 | 4.1e-12 / 0 | 7.8e-15 / 2.2e-16 |
| **pycosmolike vs nofma** | 6.9e-14 / 9.9e-15 | 7.0e-14 / 1.0e-14 | 4.1e-12 / 1.4e-14 | 4.6e-14 / 1.0e-14 |
| **pycosmolike vs default** | 4.8e-13 / 1.9e-14 | 3.8e-13 / 1.8e-14 | 4.3e-12 / 1.5e-14 | 4.6e-14 / 1.0e-14 |
| default vs the challenge's `challenge1.modelvector` | 2.3e-3 / 4.4e-4 | 3.3e-3 / 6.4e-4 | 9.9e-2 / 3.5e-4 | 5.2e-2 / 1.8e-3 |
| the Fisher paper's model vector vs the challenge's | 6.7e-4 / 1.7e-4 | 1.6e-3 / 1.4e-4 | 5.3e-3 / 1.1e-4 | 2.6e-2 / 1.7e-4 |

pycosmolike and the O0 build agreed bit for bit on 1558 of the 2115 entries with the first `legacy/gsl.py` (the rows above are from Nov 13; with the rewritten one, 487 entries, and ξ± moved: below, Nov 14). The γt column is the exception to the floor: There pycosmolike differs from O0 by up to 4.1e-12 (on entry 1888, γt pair 53 and angle bin 13 counted from 0, whose value is 5e-3 of the block's largest; 2.9e-14 of that largest value in absolute terms), where O0 and nofma differ by 2.0e-14 on that entry and by 6.2e-14 at most over the block. A probable cause, not checked: The non-Limber γt below ℓ = 150 goes through FFTs, and `legacy/fftw.py` uses NumPy's FFT, which is not bitwise FFTW's; the non-Limber step amplifies such differences, as in the Fourier project's non-Limber C_gs (below). Against the challenge, under its covariance: Δχ² = 1.82 for the C (ξ+ 0.0009, ξ− 0.0014, γt 0.60, w 0.33), against 0.0104 for the Fisher paper's own model vector at the same point (computed in 2025 with the CoCoA of that time).

## Fourier space, the data vector

Assembled from the interface's Limber spectra (`fourier_dv.py`), since the Roman Fourier project is not checked out; the challenge's Fourier vector has massless neutrinos and Limber clustering.

| Comparison | C_EE | C_gs | C_gg |
|---|---|---|---|
| nofma vs default (floor) | 2.2e-15 / 6.7e-16 | 4.3e-13 / 8.9e-16 | 1.1e-15 / 2.2e-16 |
| O0 vs default (floor) | 2.3e-15 / 6.7e-16 | 4.3e-13 / 8.9e-16 | 1.4e-15 / 3.3e-16 |
| fastmath vs default (reordered) | 1.0e-15 / 2.2e-16 | 4.6e-15 / 2.2e-16 | 8.9e-16 / 2.2e-16 |
| **pycosmolike vs O0** (Nov 13) | 0 (all identical) | 0 (all identical) | 0 (all identical) |
| **pycosmolike vs default** | 2.3e-15 / 6.7e-16 | 4.3e-13 / 8.9e-16 | 1.4e-15 / 3.3e-16 |
| default vs the challenge's `challenge1.modelvector` | 1.8e-3 / 3.8e-4 | 1.8e-1 / 5.3e-4 | 2.4e-3 / 2.9e-4 |

Against the challenge: Δχ² = 1.72 for the C (C_EE 0.015, C_gs 0.043, C_gg 1.63), against 0.064 for the Fisher paper's model vector.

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

**pycosmolike, before the kernels.** The whole covariance was impractical in pure Python (on one observable, more than 10 minutes in one early stage, the all-pairs Limber spectra, which the C does in 26 s on 8 threads). Its Gaussian chain was first tested kernel by kernel on small synthetic inputs (`cov_kernels.py`), after one fix (`gaussian_cov.py`'s `gaussian_project_cov` wrote `covariance[i, j]` into the list of row views its caller passes, which takes only `[i][j]`; the same error, not yet raised, was fixed in `assembly_cov.py`):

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

## The Roman Fourier project

CoCoA's Fourier-space project, github.com/CosmoLike/cocoa_roman_fourier at 36ae7a8 (Oct 16, 2026), cloned read-only into the build folder, built against the same core (default and O0, by the external harness) and driven as its likelihood does (`fourier_project.py`). Its vector: `init_binning_fourier(15, 30, 4000, 4000)`, then `compute_Mx2pt_N_masked<1,3>`: C_EE in Limber, C_gs and C_gg non-Limber below ℓ = 150 unless `adopt_limber_gs`/`_gg` is set, (1 + m) per source leg. Today's `combo_3x2pt.yaml` defaults are accuracy boost 2, `pk_z_refinement` 2 (a finer z grid for P(k, z)), and non-Limber C_gs and C_gg; the challenge's yaml sets the boost to 1.

Δχ² against the challenge's vector under its covariance (all / C_EE / C_gs / C_gg; 1528 kept entries); "z m" is `pk_z_refinement`, L0 non-Limber, L1 Limber:

| Vector | Δχ² vs the challenge |
|---|---|
| z2, L0 (the project's defaults at boost 1) | 5.22 / 0.014 / 0.43 / 2.03 |
| z1, L1 | 1.72 / 0.015 / 0.043 / 1.63 |
| z2, L1 | 0.52 / 0.014 / 0.042 / 0.46 |
| z4 or z8, L1 | 0.41 / 0.014 / 0.041 / 0.35 |
| the Fisher paper's vector | 0.064 / 0.008 / 0.018 / 0.043 |

Median |frac| is 4 to 4.5e-4 in every row. The challenge was made with Limber C_gs and C_gg. The Limber assembly of `fourier_dv.py` above equals the project's vector at z1, L1 to 3e-15 (1034 of 1528 entries identical).

Rounding floor, O0 vs default: 4.3e-13 in Limber; 8.7e-9 in the non-Limber C_gs (on entries above 1e-3 of their error; 1e-11 of the error in absolute terms).

pycosmolike, run through the translated core templates of the same calls (Nov 13, with the first `legacy/gsl.py`; not rerun since): at z1, L1 bit-identical to O0 on all 1528 entries; at z2, L0, C_EE identical, C_gg within 1e-14, and C_gs different from O0 only in the five non-Limber bands below ℓ = 150, by at most 4.7e-8 (4e-11 of the error), from the FFT stand-in (`legacy/fftw.py` uses NumPy's FFT, not bitwise FFTW's), which the non-Limber step amplifies as it amplifies the C builds' spread.

## Why today's core differs from the 2025 challenge vectors

The June 2025 code (CoCoA aa1530b2, cocoa_roman_real 8a13be5, cocoa_roman_fourier 407a35a), built out of tree in the build folder and run with CAMB 1.5.9 (CoCoA's 2025 version) on the 2025 likelihood grids, gives back the Fisher paper's vectors to 4e-14 (real) and 6e-14 (Fourier), Δχ² 0.0104 and 0.064 against the challenge. The gaps of today's core (with CAMB 2.0.5) come from:

| Block (Δχ²) | Source | Evidence | Δχ² after it |
|---|---|---|---|
| γt (0.60) | Non-Limber galaxy–galaxy lensing became the default (it did not exist in 2025) | core 7ce8a79, "cosmo2D: non-Limber galaxy-galaxy lensing (C_gs_tomo, adopt_limber_gs)"; cocoa_roman_real f75cc69, "Non-Limber ggl default" (Sep 28, 2026) | 0.018 with `adopt_limber_gs` = 1; 0.002 also with the 2025 z grid |
| w (0.33) | The non-Limber clustering switches to Limber at 0.2%, not 1% | core 8b3ec5a (Sep 30, 2026), `cosmo2D.c` line 1556, its comment giving the accuracy reason | 0.036 at 1% with the 2025 inputs (a rebuilt copy) |
| w | The z grid of P(k, z): Today's at refinement 1 is coarser than converged; the challenge carries the 2025 grid | runs on both grids | 0.28 → 0.097 |
| C_gg (1.63) | The z grid of P(k, z) | refinement 1 → 4 | 1.63 → 0.35 (0.32 on the 2025 grid) |
| C_gg | CAMB 2.0.5 against 1.5.9 | same grids, both CAMB versions | 0.32 → 0.094 |

None of these is a bug in today's core: Two are deliberate model and accuracy changes, recorded in their commits, and two are inputs (the z grid, the CAMB version). Not settled: with identical inputs, today's core at the 1% tolerance still differs from the 2025 core by Δχ² 0.027 in w (smooth, growing with angle), and today's Limber C_gg differs from 2025's by 0.05 (integration accuracy ruled out). Both were traced by the bisection (Nov 14, 2026: the bisection, below). A side finding: At the real-space DC1 maximum-likelihood point (massive neutrinos, m_ν = 0.06 eV), `pk_z_refinement` 1 against 2 moves the vector by Δχ² 0.076 under the challenge's covariance; the likelihood's comment gives "at most 0.004" for the same change, and the two numbers were not measured at the same point.

## Nov 14, 2026: `gsl.py` rewritten

`legacy/gsl.py` was rewritten from the published algorithms (its docstring cites them); the tests were rerun with it. Max / median |frac| per block over the mask's entries, as above.

| Comparison | ξ+ | ξ− | γt | w |
|---|---|---|---|---|
| **pycosmolike vs O0** | 1.7e-7 / 1.0e-10 | 2.6e-6 / 5.4e-10 | 4.1e-12 / 0 | 5.8e-15 / 2.2e-16 |
| **pycosmolike vs default** | 1.7e-7 / 1.0e-10 | 2.6e-6 / 5.4e-10 | 4.3e-12 / 1.5e-14 | 4.6e-14 / 1.0e-14 |
| pycosmolike vs its Nov 13 vector | 1.7e-7 / 1.0e-10 | 2.6e-6 / 5.4e-10 | 1.1e-15 / 0 | 2.0e-15 / 0 |

Δχ² under the challenge's covariance: pycosmolike vs O0 and vs default 7.3e-10 (ξ+ 1.6e-11, ξ− 6.6e-10, γt and w below 1e-20), against 1.6e-20 between O0 and default; against the challenge, Δχ² = 1.82, as for the C. 487 of the 2115 entries are identical to O0. γt and w are unchanged; ξ± moved beyond the C builds' spread (4.8e-13), at the smallest angles (the first angle bin, 2.5 to 3.4 arcmin: 2.6e-6; the eighth and later below 3e-9). The cause is the derivatives of the Legendre polynomials at the bin edges (x = cos θ as close to 1 as 1 − 2.6e-7, ℓ up to 100,000), to which the bin-averaged ξ± are sensitive: Recomputing them in 80-bit long double gives ξ± that differ from the rewritten module's by 1.4e-11 at most, and from the C's by 2.6e-6, so the change is a gain in accuracy over the C's, not a loss. Not settled: Whether the C's ξ± at the smallest angles should change too.

Fourier space (`fourier_dv.py`): C_EE and C_gg identical to O0 on every kept entry; C_gs on 827 of 868, the others within 4.4e-16; against default, as O0 against default (2.3e-15, 4.3e-13, 1.4e-15). The covariance's Gaussian kernels (`cov_kernels.py`) are identical to the default build's, and the Numba kernels to their plain loops (`test_kernels.py`, all identical). The coarse covariance (`COV_LOW=1`) differs from the Nov 13 Python run by 3.1e-16 over the whole kept matrix, and from the C builds as before (whole matrix 2.2e-7 against default, 2.4e-7 against O0; O0 against default 7.1e-8).

## Nov 14, 2026: the version toggle (`cosmolike_version`)

The toggle (the repository's README, The version toggle; `tests/README.md` for the commands), at the Fisher paper's maximum-likelihood points.

`"3ab49b0"` (the default) after the toggle was added: the real-space vector and both Fourier vectors of `fourier_dv.py` (Limber and non-Limber C_gg) identical bit for bit to the Nov 14 vectors above.

`"dc1"`, with CAMB 1.5.9 on the 2025 likelihoods' grids (the inputs `camb_inputs.py` makes are identical to those of the 2025 C build's runs, but for the repeated z = 3.0 in the 2025 z_1D grid, which today's interface refuses), against the Fisher paper's model vectors: Δχ² under the challenge's covariance (each block under its own sub-covariance) and max |frac| per block, over the mask's kept entries (entries below 1e-3 of the block's largest |value| left out of the fractional measure). Against the 2025 C build's vectors the numbers are the same to the digits shown (that build gives the paper's vectors to 7e-14).

| pycosmolike | all | ξ+ | ξ− | γt | w |
|---|---|---|---|---|---|
| `"dc1"`, Δχ² | 0.044 | 8.4e-5 | 2.0e-4 | 8.2e-4 | 0.027 |
| `"dc1"`, max \|frac\| | | 2.5e-4 | 3.4e-4 | 5.4e-3 | 1.6e-2 |
| `"3ab49b0"`, Δχ² | 1.70 | 7.1e-4 | 1.3e-3 | 0.60 | 0.31 |

| pycosmolike | all | C_EE | C_gs | C_gg |
|---|---|---|---|---|
| `"dc1"`, Δχ² | 0.073 | 1.5e-3 | 5.5e-3 | 0.050 |
| `"dc1"`, max \|frac\| | | 4.6e-4 | 2.6e-3 | 5.6e-4 |
| `"3ab49b0"`, Δχ² | 1.70 | 3.1e-3 | 0.021 | 1.63 |

The two residuals named above remain: w (Δχ² 0.027) and C_gg (0.050); the bisection below traces them.

The switches checked against the C: Today's C with the same settings (a copy of the core rebuilt at the 0.01 tolerance, `adopt_limber_gs` = 1, the same inputs) gives the same Δχ² against the paper (0.044; w 0.027), and pycosmolike's `"dc1"` vector differs from it as the Python differs from the C on Nov 14 (γt and w within 6.1e-14; ξ± up to 2.6e-6 at the smallest angles, from `gsl.py`; Δχ² 7.3e-10). In Fourier space, pycosmolike's `"dc1"` vector equals the O0 build's Limber assembly on the same inputs (C_EE and C_gg identical, C_gs within 4.4e-16), and the Fourier project's own assembly in Python (`fourier_project.py`) under `"dc1"`, with the likelihood's flags for non-Limber C_gs and C_gg, gives the Limber vector (C_gs and C_gg identical, C_EE within 4.4e-16).

## Nov 14, 2026: the bisection

The June 2025 core is cocoa-cosmolike-core e61785d ("updated links to get repo from sbucosmolike forks," Jun 12, 2025), whose `cosmolike/` equals CoCoA aa1530b2's. Each commit tested was built out of tree with the Roman real-space interface of its date, as that interface's makefile lists the sources, and run on the same inputs (CAMB 1.5.9 on the 2025 grids), with the known switches at their 2025 settings (Limber γt; w's tolerance 0.01). The build path rebuilds e61785d to 3e-14 of the 2025 build. Δχ² below is under the challenge's covariance, over the mask's kept entries.

**Real space.** The paper's real-space vector was made from a distance grid z_1D that repeats the node z = 3.0 (220 nodes); the 2025 code run on the 219 nodes that today's code accepts (`camb_inputs.py` drops the repeat) differs from the paper by Δχ² 0.010, all in w (max |frac| 1.9e-3). The 2025 `chi_all` takes dχ/da from the neighboring nodes, so a repeated node changes it near z = 3; today's `chi_all` and `set_distances` refuse a repeated node. This is an input, not code. Against the 2025 code on the 219-node grid, today's code (with the known switches) differs by Δχ² 0.042 (w 0.025). The bisection of w:

| Core commit | Δχ² vs the 2025 code: all | w |
|---|---|---|
| ec71741 ("Small deletion on generic interface," Aug 25, 2025) | 0.0028 | 5.8e-4 |
| 9544956, 0c73862 (Apr 2 and 29, 2026) | 0.0031 | 7.6e-4 |
| 279910e ("Cosmo2d 50% faster on 3x2pt," May 9, 2026) | 0.0063 | 2.7e-3 |
| e7a51af (Sep 28, 2026) | 0.0038 | 2.7e-3 |
| 0082374 (Sep 28, 2026) | 0.039 | 0.023 |
| 3c9ed69 (Sep 28, 2026), and every later commit tested | 0.042 | 0.025 |

The commits found, all deliberate:

- **0082374** ("cosmo2D: separable growth in the subtracted Limber term of non-Limber C_gg," Sep 28, 2026): The non-Limber C_gg is C_FFTLog(P_lin) + C_Limber(P_δ) − C_Limber(P_lin), and the subtracted term changed from `p_lin(k,a)` to `gf*gf*p_lin(k,1.0)`, the separable growth of the FFTLog term. Its message: With massive neutrinos the two linear terms "never cancelled at high l: C_gg below the switch carried a -0.85% to -1.6% offset, and the 1% early exit fired near l = 50"; it gives Δχ² 0.0083 for roman_real.
- **3c9ed69** ("cosmo2D: per-lens-bin pivot for the FKEM separable spectrum," Sep 28, 2026): The separable spectrum became (D(z)/D(a_piv))² P_lin(k, a_piv), anchored at a_piv = 1/(1 + zmean(bin)), in the FFTLog term and the subtracted term; `COSMO2D_FKEM_PIVOT_Z0` keeps z = 0.
- **279910e** (May 9, 2026): The table sizes N_a 225 → 256 and N_ell 300 → 512. The 2025 core had 300 and 350; dad0eed ("Squash merge with dev - version 4.0," Aug 25, 2025) made them 225 and 300. a3d19e2 ("cosmo2D: internal coarse ell grid for the C_ss/C_gs tables," Sep 28, 2026) added a coarse 192-node grid.
- **05937ea** ("small updates and bug fixes from YZ and JX cosmolike_core (SBU-cosmo org)," Apr 1, 2026), for Fourier space: The 2025 Fourier assembly read `C_gg_tomo_limber(like.ell[i], nz, nz)` (and C_ss, C_gs), tables of 350 nodes in ln ℓ interpolated linearly; 05937ea changed it to `C_gg_tomo_limber_nointerp(like.ell[i], nz, nz, 0)`, exact at the multipoles. `fourier_dv.py`, which calls the exact spectra, gives Δχ² 0.064 against the paper even from the 2025 build (C_gg 0.055).

Today's C with the first three switched back (a rebuilt copy: tolerance 0.01, `COSMO2D_FKEM_PIVOT_Z0`, the subtracted term at P_lin(k, a), N_a 300, N_ell 350, no coarse grid) differs from the 2025 code by Δχ² 0.0013 (ξ+ 2.4e-5, ξ− 6.1e-5, γt 4.8e-4, w 4.5e-4). The remaining code difference is mostly in dad0eed, a squash of the 2025 development branch with no finer history in the repository (ec71741 against the 2025 code: 0.0028). The 2025 a_min (z = 10, today z = 40) changes nothing.

**pycosmolike.** The four were added to `"dc1"` (the repository's README, The version toggle, points 5–8). `"3ab49b0"` after the change: the real-space vector and both Fourier vectors of `fourier_dv.py` identical bit for bit to the Nov 14 vectors. `"dc1"` in real space differs from the C copy above as the Python differs from the C on Nov 14 (Δχ² 7.3e-10; γt and w within 7e-14). The Fourier vector of `"dc1"` is now the project's assembly (`fourier_project.py`; `tests/README.md`). Against the Fisher paper's vectors (Δχ², max |frac|):

| pycosmolike `"dc1"` | all | ξ+ | ξ− | γt | w |
|---|---|---|---|---|---|
| after the bisection, Δχ² | 0.0078 | 2.5e-5 | 6.3e-5 | 4.8e-4 | 0.0067 |
| after the bisection, max \|frac\| | | 4.2e-4 | 3.2e-4 | 3.1e-3 | 1.9e-3 |
| Nov 14, Δχ² | 0.044 | 8.4e-5 | 2.0e-4 | 8.2e-4 | 0.027 |

| pycosmolike `"dc1"` | all | C_EE | C_gs | C_gg |
|---|---|---|---|---|
| after the bisection, Δχ² | 0.036 | 1.8e-4 | 7.0e-4 | 0.034 |
| after the bisection, max \|frac\| | | 8.4e-4 | 1.4e-3 | 2.8e-4 |
| Nov 14, Δχ² | 0.073 | 1.5e-3 | 5.5e-3 | 0.050 |

Not to rounding. What remains:

- **Real space, w (0.0067):** mostly the repeated node of the 2025 distance grid, an input (the code alone leaves 4.5e-4 in w against the 2025 code on 219 nodes).
- **Fourier space, C_gg (0.034):** 0.033 of it is the highest lens bin, where `"dc1"` lies 2.5e-4 above the paper at every multipole (other bins about 1e-5, up to 2e-4 at the two lowest multipoles of the first lens bin). The 2025 build itself shows it: Its exact C_gg of that bin (the vectorized binding) lies 3e-4 above its own table (the paper's), while today's exact C_gg agrees with the 2025 exact one to 6e-5. Not settled: why the 2025 table and the 2025 exact spectrum of that bin differ.
- **Both spaces:** the code differences of the Aug 25, 2025 squash (about Δχ² 0.001), not traced further.

## Nov 15, 2026: Numba kernels for the data vectors

The data vectors' hot loops got Numba kernels, as the covariance's had (the repository's README, Conventions: Speed). A profile of the real-space vector found its time in the Legendre sums of ξ±, γt, and w, the reads of the C_l tables at every integer multipole (`limber_fill_interp`, through `simde.py`'s emulated gathers and fused multiply-adds), the bin-averaged kernels (4.5 million calls of `set_bin_average`), the three Limber engines (the RSD kernel `W_RSD` alone 677,000 calls), the non-Limber γt and w (FFTLog), and the lensing efficiencies; the setup's, in `read_table`, which parsed the covariance's 22.5 million numbers one by one. Each now runs compiled, the functions they call from other modules through compiled twins, in the plain loops' operations and order.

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

- **NumPy's complex division is not CPython's.** The plain FFTLog loop divides NumPy scalars (the Lanczos coefficients are a NumPy array, and so are the Gamma ratios it recurs on), which NumPy does by Smith's method with one division and a reciprocal scale, while CPython and Numba divide twice; the two differ in the last bit. A first kernel differed from the plain loop by up to 2.2e-17 in 524 of the 2,115 entries; `accel.cdiv_np` divides as NumPy does, and the kernel then agreed bit for bit. In the same way the kernels' complex `log`, `exp`, and `sin` follow CPython's cmath (whose `log` goes through the C library's `hypot`, not Python's `math.hypot`), checked on 300,000 random arguments.
- **`read_table`'s fast path** reads a file of plain decimal fields with NumPy's parser, which rounds correctly as `strtod` does: the same doubles on every value of the challenge's tables. A field NumPy cannot read whole (such as `3e`, which `strtod` reads as 3) sends the file to the plain parser; a first version let NumPy's error through.

The non-Limber w's FFTLog sum (`C_cl_tomo_core`, about 1.4 s of the real-space vector's 2.6 s), whose loops have the same form as the non-Limber γt's, got its kernel after the next section's changes: The real-space `"3ab49b0"` vector then takes 1.1 s after a 4.2 s setup (2.2 times the C) and `fourier_dv.py` 1.8 s, both bit for bit the same as before.

## Nov 15, 2026: the highest lens bin's C_gg, and the repeated z = 3.0 node

**The cause.** The Fisher paper's Fourier vector, like its real-space one, was made from the 2025 distance grid with the node z = 3.0 repeated (220 nodes). The 2025 Fourier build run on that grid gives the paper's vector to 6.2e-14; run on the 219 nodes that `"dc1"` was given until now, it gives C_EE and C_gs within 1.9e-5 of the paper, C_gg of lens bins 0–6 within 2.4e-14, and C_gg of the highest lens bin 2.9e-4 to 3.4e-4 above the paper at every multipole, the offset `"dc1"` showed. The 2025 build's exact C_gg of that bin moves by the same amount with the grid (−2.9e-4 to −3.2e-4 at ℓ = 50 to 3000), so the offset reported on Nov 14 between its exact spectrum and its table came from comparing the two grids, not from the table. So the offset is the repeated node, an input.

The repeat changes dχ/dz only between z = 2.97 and 3.07, by up to +0.9% below z = 3 and −0.5% above it (the 2025 `chi_all` takes the derivative from the neighboring nodes, which there are one-sided). Inside the highest lens bin (z 1.24 to 3.99, about a tenth of its galaxies between 2.9 and 3.1), the Limber integral samples that step at a few of its Gauss–Legendre nodes, so its effect depends on the rule: −3e-4 with the 2025 rule (60 nodes over [amin_lens, amax_lens]), +6e-5 with today's (128 nodes for C_gg, the range split at the near edge of the lens n(z) when magnification widens it; core 7e8f5d6, "cosmo2D: a lens range widened by magnification gets one Gauss-Legendre rule on the n(z) and one on the foreground," Sep 30, 2026). The 2025 core used 60 nodes for the Limber C_ss, C_gs, and C_gg; the squash dad0eed ("Squash merge with dev - version 4.0," Aug 25, 2025) made them 40, 90, and 90, and later commits 96, 64, and 128. Without the repeat, going back to the 2025 rules moves C_gg by at most 6.5e-5, and the C_gg block then differs from the paper by Δχ² 0.051, as the 2025 build on the same 219 nodes does (0.051); with the repeat, the rules move the highest lens bin by about 3.5e-4.

**The repeated node under `"dc1"`.** `cosmo3D.chi_all` and `a_chi` find the bracket by bisection, as the 2025 code did, and `generic_interface.set_distances` accepts the repeat (the repository's README, The version toggle, point 9); `camb_inputs.py` keeps it, and its inputs then equal the 2025 runs' bit for bit in both spaces. The Numba twins (`_chi_all_nb`, `_a_chi_nb`) bisect the same way: The `"dc1"` vectors with the kernels on and off are identical bit for bit (real space and the Fourier project), and `"3ab49b0"` is unchanged bit for bit (the real-space vector and both vectors of `fourier_dv.py`). `test_kernels.py` then passed in full (all 65 outputs identical). Against the Fisher paper's vectors (Δχ²):

| pycosmolike `"dc1"` | all | ξ+ | ξ− | γt | w |
|---|---|---|---|---|---|
| the repeated node | 0.012 | 2.5e-5 | 6.3e-5 | 4.8e-4 | 0.011 |
| the repeated node and the 2025 Limber rules | 0.00060 | 2.1e-5 | 4.9e-5 | 3.0e-4 | 6.7e-5 |
| Nov 14, 219 nodes | 0.0078 | 2.5e-5 | 6.3e-5 | 4.8e-4 | 0.0067 |

| pycosmolike `"dc1"` | all | C_EE | C_gs | C_gg |
|---|---|---|---|---|
| the repeated node | 0.059 | 1.8e-4 | 7.0e-4 | 0.057 |
| the repeated node and the 2025 Limber rules | 0.00077 | 5.1e-5 | 3.9e-4 | 4.7e-6 |
| Nov 14, 219 nodes | 0.036 | 1.8e-4 | 7.0e-4 | 0.034 |

The repeated node alone makes `"dc1"` farther from the paper, since today's rules sample its step differently; with the 2025 rules as well (60 nodes for the Limber C_ss, C_gs, and C_gg, one rule per lens bin; the README, The version toggle, point 10), both spaces come within Δχ² 0.001 of the paper, the largest fractional differences 1.6e-3 (w) and 5.6e-4 (C_gs). With that change too, the `"dc1"` vectors with the kernels on and off are identical bit for bit (real space and the Fourier project), and `"3ab49b0"` is unchanged bit for bit (the real-space vector and both vectors of `fourier_dv.py`).

**A known limit.** What remains, Δχ² below 0.001 in each space, lies within the code differences of the squash dad0eed, which has no finer history in the repository (against the 2025 code on the same inputs, ec71741 differs by 0.0028 in real space, of which the Limber rules are part). It is not traced further.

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

The C runs 2.3 times faster on four threads than on one at `COV_LOW=1` and 2.0 times on the block, with identical results; the 43 s on four threads at `COV_LOW=1` given above (Nov 13) was not reproduced (12.6 s), and that run's conditions are not recorded. Before the changes, the Python on one thread took 2.9 times the C's time at `COV_LOW=1` and 3.6 times on the full-accuracy block; by stage, the Gaussian spectra 7.6 times, the σ² tables before the first shell 64 times, and the shells 1.7 times. After them, the block takes 1.29 times the C's time on one thread (280.7 s against 217.6 s) and about 1.2 times on four (about 135 s against 110.8 s).

**What changed** (each kernel beside its plain loop, the plain loops unchanged; the rules in the README, Conventions: Speed), from a profile of the block: the lensing efficiencies' n(z) loop (`spectra_cov._lensing_efficiency_cov_density_nb`, about 170 s before), the σ² tables (`cosmo3D.sigma2_fields_build`, three kernels per scale factor around NumPy's FFTs), the non-Limber per-multipole transfer loops (`nonlimber_cov`), the k grids of the FFTLog (`fftlog_cov`), and the finiteness scans and copies of `matrix_interface_cov`, `production_interface_cov`, and `components_interface_cov` (NumPy, the same decisions and copies); parallel over independent items: the tree averages of the shells (`_tree_averages_logk_cov_nb`, over blocks of 128 pairs), the Limber sums (over multipoles), the Gaussian and connected matrices (`assembly_cov`, over their tasks), and the halo moments (`halo_cov`). The Gaussian projection (`_gaussian_project_cov_nb`) now advances all its sums together, one multipole at a time, over copies of the operators transposed in chunks of 256 multipoles: one Gaussian task at full accuracy (15 × 15 bins, 99,999 multipoles) 28–37 ms → 8.3–8.8 ms per call, and 7.1 ms with its columns padded to a multiple of 4 (the README, Conventions: Speed, SIMD lanes). Variants that kept two or four columns side by side in a small array (13–19 ms) or 2 × 4 sums in scalars (17 ms) were slower, and LLVM packed none of their FMAs.

**Threads and threading layers,** on a trial subset (`COV_LOW=1`, rows 0:40: 820 of the 10,011 Gaussian tasks, every stage present), seconds of the covariance (wall), the process's user CPU in brackets:

| Layer | 1 thread | 2 | 4 | 8 |
|---|---|---|---|---|
| tbb | 28.9 (31) | 24.3 (37) | 22.3 (46) | 25.0 (62) |
| omp | 31.3 (37) | 30.0 (59) | 23.4 (81) | 24.6 (153) |
| workqueue | 29.6 (32) | 23.4 (35) | 19.9 (40) | 23.1 (55) |

The same subset took 88.5 s on one thread before the changes. Four threads are fastest under every layer and eight slower (the laptop has 4 cores, 8 hardware threads); at this setting most of what remains is serial Python around the kernels. On the full-accuracy block on four threads, in alternating runs, TBB took 133.9 and 138.6 s and workqueue 137.4 and 140.8 s, within the spread between runs (about 5 s): The layer stays Numba's default (TBB), and `accel.DEFAULT_THREADS` is 4. The shells gain most from the threads; the Gaussian spectra's remaining time is serial Python and NumPy (the FFTLog's FFTs and Mellin coefficients, the radial windows).

**The full covariance,** full accuracy, all 141 rows, four threads (TBB): 242.7 s (CPU 610.9 s user and 8.8 s system, peak 1.81 GB), against 1,414 s on one thread on Nov 13 and the C's 308 s on seven. Stages: Gaussian spectra 85.9 s, geometry 6.9, Gaussian blocks 44.7 (10,011 tasks; 374 s on Nov 13), the observable signal 0.7, before the first shell 3.7, the 672 shells 97.2, SSC and connected 3.6 (before the padding of the Gaussian projection, which saves 19% of its time per call; not rerun). The full covariance on one thread after the changes was not run (about 330–380 s, inferred from the block's stages), nor the C's on one or four threads.

**Equality.** Every output above is identical bit for bit to the code's before the changes: the trial subset on 1, 2, 4, and 8 threads under every layer (12 runs) and after the padding, `COV_LOW=1` with all rows, and the full-accuracy block on one and four threads under both layers; the full covariance's rows 0:10 equal the block before the changes in all four matrices and both signals. `test_kernels.py` runs every case on 1, 4, and 8 threads against the plain loop: all 216 outputs identical on Nov 17, and, in full again on Nov 18 with the kernels of the next section, all 249 outputs identical (15 min 39 s, peak 2.6 GB). The data vectors' path is unchanged but for `accel.py`: The real-space vector and both vectors of `fourier_dv.py` are identical bit for bit to their Nov 14 versions.

**The last bits since Nov 13.** The full covariance is not bit for bit the Nov 13 run's: The largest difference over √(C_ii C_jj) is 3.7e-16 in the Gaussian part, 5.9e-15 in the SSC, 5.3e-14 in the connected part, and 4.0e-16 in the total, far below the 3.3e-7 between the O0 and default C builds, and the mean signals differ only in the γt and w rows (at most 4.1e-17 of the largest signal). The changes above do not cause it: The commit of Nov 14 gives today's bits, identical at `COV_LOW=1` with all rows and on a full-accuracy block of the γt and w rows (128:141), where both differ from the Nov 13 runs as today's code does. The change therefore came between the Nov 13 runs and that commit, most likely the rewrite of `legacy/gsl.py` (inferred, not tested), which this file recorded at the commit (Nov 14 above: 3.1e-16 at `COV_LOW=1`). Its complex log Gamma, from SciPy, differs from GSL's in the last bits (by up to 3.4e-13 in ln|Γ|; next section) and enters the covariance through the Mellin coefficients of the non-Limber spectra, which only pairs with a lens field use (as the mean signals' differences do), and of the σ² tables, where it moves σ² by about 7e-15 (next section). CAMB's inputs are identical on 1 and 8 threads and on a repeat.

## Nov 18, 2026: outside DC1's paths

The entry points of the Roman real-space bindings that DC1 does not use (the bindings' 134 names, less the data vector, `xi_pm_tomo`, `w_gammat_tomo`, `w_gg_tomo`, the Limber spectra, and the covariance), the options that change the data vector, and the CMB-lensing functions (through the Python modules, since the bindings do not expose them). Each case is one process: DC1's real-space dataset, the option, the real-space ML point under `"3ab49b0"`, then the calls, on one thread, in the Python and in the C's default and O0 builds. Single runs with other jobs on the machine: The times show the scale. A first call includes building the tables later calls reuse. Comparisons are max |Δ| over the largest |value| (for a data vector, per block over the mask's entries); for an option, of its shift (the vector with the option minus the DC1 vector), the spread being O0 against default.

| Entry points | Python (s) | C default / O0 (s) | Against the C |
|---|---|---|---|
| Fourier-space derivatives and scale cuts (`dlnC_ss_dlnk_tomo_limber`, `rf_C_ss_tomo_limber`) | 0.04–71.7 (first call) | 0.00–0.09 / 0.00–1.8 | within spread |
| real-space derivatives (`dlnxi_dlnk_pm_tomo_limber`, `rf_xi_tomo_limber`) | 0.5–92.6 (first call) | 0.01–8.5 / 0.01–89.7 | differ, up to 2.7e-6: the Legendre difference (below) |
| halo model: `growfac`, `p_lin`, `Pdelta`, `hb1nu`, `ia_window_2h`, `fnu`, `bias_norm`, `u_nfw_c`, `ia_f_red_central` | 0.00–8.3 | ≤ 0.04 / ≤ 0.18 | bit for bit or within spread |
| halo model: `sigma2`, `conc`, `dlognudlogm`, `set_HOD`, `ngal`, `bgal`, `p_gm`, `p_gg` | 0.00–94.4 (`p_gm`, `p_gg` first calls) | 0.00–0.19 / 0.00–3.9 | bit for bit or 1e-15 to 9e-15 (below) |
| 1-halo IA spectra `ia_p1h_II`, `ia_p1h_dI` | 0.00 | 0.00 | up to 7e-13 (below) |
| options: Limber w, Limber γt, magnification, magnification with b2, HOD galaxies, TATT IA | 1.0–180.4 | 0.44–0.99 / 2.6–10.9 | within spread (Limber γt 2.8e-14 against 8.2e-15) |
| options: linear P(k), IA per redshift bin, halo-model IA, baryons (`init_baryons_contamination`), `compute_baryon_pcas` | 1.1–20.4 | 0.60–2.9 / 2.1–7.7 | γt and w within or at the spread; ξ± up to 3.8e-9, peaking at the smallest angle bin: the Legendre difference, and for halo-model IA the 1-halo spectra too (below) |
| non-Limber `C_gg_tomo`, `get_gs_redshift_bins`, `compute_data_vector_3x2pt_real_sizes` | 0.00–0.42 | 0.00–0.14 / 0.00–0.35 | within spread or bit for bit |
| CMB lensing: `C_kk`, `C_gk`, `C_ks`, `w_ks_tomo`, their derivatives and scale cuts | 0.005–276.4 (`RF_w_ks_tomo`) | no binding | not compared; all finite |

HOD galaxies need `adopt_limber_gs = 1` and `adopt_limber_gg = 1`, and halo-model IA `adopt_limber_gs = 1`, in the C and the Python alike (the C stops otherwise). `compute_chi2` and `compute_add_fpm_3x2pt_real_any_order` run (each build's own vector in, so they carry the DC1 vector's known ξ± difference). Not run: `legacy/cosmolike/tinker_emulator.py` (its import fails, as documented: Its C does not compile against the core); NLA_LF IA (`ia_redshift_evolution = 1`), which stops in the Python and the C alike ("Missing Luminosity function": no input supplies one); the clusters (no binding, and the core gives no example of their inputs); IA and bias spectra from Python's FAST-PT (`ia_code = 1`, `set_IA_PS`, `set_bias_PS`: they need FAST-PT's tables); the CMB-lensing auto band powers (they need a binning matrix).

**The same Legendre difference outside DC1's paths.** The real-space derivatives `dlnxi_dlnk_pm_tomo_limber` and `rf_xi_tomo_limber` differ from the C by up to 3.5e-7 and 2.7e-6 (max |Δ| over the largest |value|), and the ξ± shifts of the options that change the data vector (linear P(k), IA per redshift bin, halo-model IA, baryons, and the baryonic PCs built from them) by up to 2.7e-9, all largest at the smallest angle bin. With GSL's own `gsl_sf_legendre_Pl_deriv_array` called in place of `legacy/gsl.py`'s (through `ctypes`, in a test process only), every one of them agrees with the C within the spread between the C's default and O0 builds (the derivatives to 1e-13 of the default build and 3e-16 of the O0 build): They are the Legendre-derivative difference above (Nov 14), filed with it. The halo-model IA shift keeps 2.0e-12 against a spread of 1.5e-12, from the 1-halo IA spectra (below).

**The 1-halo IA spectra.** `ia_p1h_II` and `ia_p1h_dI` (a = 0.7, 60 values of k from 1e-3 to 50 h/Mpc) differ from the C by up to 5e-14 below k = 0.5 h/Mpc, where the C builds differ by 7e-15, and by 1.7e-12 to 3.4e-12 above it, where the C builds differ by 2.5e-12 to 4.0e-12. The offset at low k comes from σ²(M, a), which differs from the C by 7e-15 (median) because `legacy/gsl.py`'s complex log Gamma (from SciPy) is not GSL's: With GSL's own `gsl_sf_lngamma_complex_e` called in its place (in a test process only), σ² agrees with the C to 7e-16 (median) and the low-k spectra to 1.4e-14; given the C's σ², the low-k spectra agree to 7.3e-15. The mass function amplifies σ²'s difference about fivefold. Above 0.5 h/Mpc the differences are within the C builds' spread. Rounding, an accepted library difference; the Gauss–Legendre tables (identical at the orders the halo model uses) and Si, Ci are not the cause.

**Rounding-level differences.** Outside DC1's paths, a few halo-model values (`sigma2`, `ngal`, `bgal`, `conc`, `p_gg`) differ from the C by 1e-15 to 9e-15, where the C builds agree to the last bit or nearly. Differences within numerical noise everywhere are accepted without tracing. Most of them come from `legacy/gsl.py`'s complex log Gamma, which is not GSL's (the 1-halo IA spectra, above): With GSL's own function in its place, `sigma2` agrees within the C builds' spread, `ngal` and `bgal` bit for bit, and `conc` to 4e-16.

**`reset_bary_struct()` and the cached data vector.** After `reset_bary_struct()` the next data vector is still the baryon-contaminated one, in the C (default build) as in the Python, bit for bit the same pattern: Loading a scenario (`init_baryons_contamination`) leaves the vector unchanged, and neither loading nor unloading takes effect until a cache key changes (here, the cosmology changed and set back). `reset_bary_struct` and the two loaders change what `p_nonlin` returns but redraw no cache key; the core's own callers redraw one (`compute_baryon_pcas_Mx2pt_N`, the likelihood's single load in `initialize`, the notebook helpers' `init_ntable_lmax`), so only direct callers of the bindings meet it. Listed on the documentation site as `cosmolike/baryons.c`, suspected bug 3; the translation keeps it, with a comment in `legacy/cosmolike/baryons.py`.

**Kernels for the slow ones.** The three slowest paths got serial kernels (the README, Conventions: Speed), each output identical bit for bit to the plain loops' (`test_kernels.py`'s new cases, and the survey's own outputs, compared by their 64-bit patterns):

- `halo.py`'s 4-wide NFW profile reads (`nfw_um4` through `simde.py`, element by element), in the 1-halo sums of `p_gm` and `p_gg`: one lane of `nfw_um4` as a twin (`_nfw_um4_lane_nb`, the same operations per lane, fused where `simde.py` fuses) and the whole coarse ln k row of the 1-halo sum as `_halo_1h_coarse_nb`, its four lanes' sums added in lane order.
- `cosmo2D_scuts.legendre_sums_filtered` (`_legendre_sums_filtered_nb`).
- `basics.spline2d_upsample_uniform` through `simde.py` (`_spline2d_upsample_uniform_nb`, fused in the four-lane columns as `simde.py` fuses), and `dlnxi_dlnk_pm_tomo_nointerp`'s setup, which now takes the routes `xi_pm_tomo` uses (`basics._set_bin_average_rows`, `cosmo2D._xi_pm_tomo_kernels_nb`).

| Call (one thread) | before | after | the C (default) |
|---|---|---|---|
| data vector with HOD galaxies | 180.4 s | 12.4 s (setup 5.3 s) | 0.99 s |
| `p_gm(k, a, 0)`, `p_gg(k, a, 0, 0)`, first calls | 88.4 s, 94.4 s | 1.26 s, 1.44 s | 0.13 s, 0.12 s |
| `RF_w_ks_tomo(k[4])` | 276.4 s | 1.5–2.8 s | no binding |
| `dlnw_ks_dlnk_tomo(k[4])` | 23.7 s | 13.3 s | no binding |
| `RF_C_ks_tomo_limber(k[4], l[3])` | 9.5 s | 3.1 s | no binding |
| `dlnxi_dlnk_pm_tomo_limber(k)`, first call | 92.6 s | 6.8 s | 0.45 s |
| `rf_C_ss_tomo_limber(k, l, ni, nj)`, first call | 71.7 s | 9.8 s | 0.09 s |

The "before" times are the survey's runs. What remains is Python around the kernels: in the HOD vector no single item above 2.4 s; in `rf_C_ss_tomo_limber`, the Limber integrands of the dC_ss/dlnk table (about 10 s); in `dlnw_ks_dlnk_tomo`, most likely `w_ks_tomo`'s table (8 s alone; inferred). The data vector with b2 ≠ 0 (52.8 s against the C's 0.88 s: the branch `C_gg_tomo_limber_nl_lin_nointerp_ells` in plain Python) got no kernel.

## Nov 18, 2026: the NPY path

Every table on DC1's paths (the n(z) files, the masks, the data vectors, and the covariances) is read by `generic_interface.read_table`; with `PYCOSMOLIKE_IO=npy` it reads a binary copy instead (`pycosmolike/npyio.py`; the copies in `PYCOSMOLIKE_TABLES`, default `~/.cache/pycosmolike/tables`, named by the reader, a table version, and the text's SHA-256). Only the two covariances take real time to read: the real-space one (159 MB of text) 4.4–5.0 s parsed against 0.05–0.1 s loaded from its copy, the Fourier one (88 MB) 2.7–3.0 s against 0.06 s; the other tables under 1.5 ms. Setup, one thread, on a machine shared with other jobs (indicative): real space 7.1 s on the text path against 2.6–3.5 s, `fourier_project.py` 3.9–4.2 s against 1.7 s, `fourier_dv.py`'s whole run 1.6 s against 1.3–1.4 s. `scripts/tables_to_npy.py --check` found every copy equal to its parse; `tests/test_npyio.py` found the 7 copies equal and the same errors on both paths for a missing and a malformed file; the real-space vector and both Fourier vectors (`fourier_dv.py`, `fourier_project.py`) are equal bit for bit on the two paths. The drivers already wrote NPY or NPZ, so no output changed.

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

**Checks.** Each kernel was checked on its own, by its cases of `test_kernels.py` and 36 vectors (the real-space vector, `fourier_dv.py`'s spectra, and `fourier_project.py`'s vector; `"3ab49b0"` and `"dc1"`; two parameter points, the maximum-likelihood one and the assumed truth; 3 rounds each), every one identical to the vectors computed before the step. Two new cases in `test_kernels.py`: the radial weights' twins (each against its plain function at 600 scale factors, every bin) and `set_growth`. With all ten kernels in place (16:00–16:13 UTC): the whole `test_kernels.py` on one thread, ALL IDENTICAL (823 s, peak 2.2 GB); the 36 vectors on the text path and on the NPY path, all identical. Before that, the covariance at `COV_LOW=1` over all 141 rows (whose Limber spectra go through the changed functions) was identical in all 11 arrays to the low covariance of Nov 17 (35.8 s on one thread).

**Times** (one thread; the second and later vectors of one process, each recomputing every cosmology cache, median; indicative, the machine shared with other jobs):

| Vector | before | after |
| --- | --- | --- |
| Real space, `"3ab49b0"` | 1.51 s | 0.45 s |
| Real space, `"dc1"` | 0.75 s | 0.31 s |
| `fourier_dv.py`, `"3ab49b0"` | 0.69 s | 0.23 s |
| `fourier_dv.py`, `"dc1"` | 0.37 s | 0.12 s |
| `fourier_project.py`, `"3ab49b0"` | 0.60 s | 0.11 s |
| `fourier_project.py`, `"dc1"` | 0.41 s | 0.14 s |

The first real-space vector of a process with a warm Numba cache went from 2.17 s to 0.71 s; the setup is unchanged by this step. Of the real-space vector's 0.45–0.55 s, about 0.37 s is now compiled time that follows the C's own operations (an exp and a log10 per P value, a(χ) and W_RSD per node and multipole, sums to ℓ = 100,000), which cannot shrink without changing the bits, and about 0.15 s is Python spread over many calls (cache checks, the FFTLog's set-up, work arrays, about 1,850 per-angle reads of cached tables). None of it is one loop any more; the rest needs restructuring across files, which waits for the object-oriented stage.

**On a quiet machine** (on Nov 18, one job at a time; the code before the step, alternated with the current code, two processes each, each vector bit for bit as before): the steady state, before and after, in real space 1.00 and 0.41 s (`"dc1"` 0.50 and 0.25 s), `fourier_dv.py` 0.45 and 0.20 s (`"dc1"` 0.26 and 0.13 s), `fourier_project.py` 0.36 and 0.09 s (`"dc1"` 0.27 and 0.11 s): 2.0–2.4 times faster, 4.2 times for `fourier_project.py`'s default vector. The table above, taken on a busy machine, overstates the code before the step. The whole `test_kernels.py`, all outputs identical, took 721–732 s warm with 1, 4, and 8 threads (peak 1.8 GB): the thread count barely changes it, likely because its plain-Python reference loops run on one thread (not measured). Left in `fourier_project.py`'s steady state: 84 calls of `zlib.crc32` take 0.007 s a vector (7% of it), and `zero4d` 0.015–0.020 s a vector under `"dc1"`; candidates, not looked into.

## Nov 18, 2026: the null change, each code's noise floor

Every value of CAMB's ln P_lin, ln P_lin,cb, and ln P_nl (all 630,000) shifted by log1p(ε), everything else unchanged, and the outputs compared with an unperturbed run of the same code, at DC1's real-space ML point: the C's default build, and the Python with its Numba kernels (4 threads for the covariance). One job at a time, peak 1.8 GB.

**The data vectors.** Both codes respond to ε = 1e-10 by exactly 1 + 1e-10, as a vector linear in P should. The departures from that scaling, the largest over the mask's kept entries, are the floor:

| | ξ+ | ξ− | γt | w | C_EE | C_gs | C_gg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Python | 5.1e-14 | 6.5e-14 | 3.5e-12 | 6.1e-14 | 1.6e-15 | 4.9e-15 | 1.3e-15 |
| C | 1.4e-14 | 1.5e-14 | 3.3e-11 | 1.1e-14 | 6.7e-16 | 2.7e-15 | 6.6e-16 |

Δχ² of the change under the challenge's covariance: 2.9e-15 for both (the scaling itself). γt's larger floor is likely its non-Limber part (FFTLog below ℓ = 150), suspected above of amplifying small changes (not traced). Against the Python–C differences of the unperturbed vectors: γt's (4.3e-12) is under the C's own floor (3.3e-11), so its probable cause (NumPy's FFT against FFTW) needs no further chase; w, C_EE, and C_gg (4.6e-14, 2.3e-15, 1.4e-15) are at the floor; C_gs (4.3e-13) is about 100 times the floor, but equal to the spread between the C's O0 and default builds (4.3e-13; the Python equals the O0 build there), a sensitivity the null change misses and the builds' compiler differences reach, so this block keeps the builds' spread as its tolerance; ξ± (2.6e-6 at the smallest angles) are far above the floor, as known (`gsl.py`'s Legendre derivatives, Nov 14 above).

**The covariance.** The largest |ΔC_ij| / √(C_ii C_jj) over the kept matrix, against the same code's unperturbed run:

| Setting | Code | ε | Gaussian | SSC | connected | total |
| --- | --- | --- | --- | --- | --- | --- |
| `COV_LOW=1` | Python | 1e-10 | 2.0e-10 | 3.5e-7 | 4.2e-7 | 4.3e-7 |
| | | −1e-10 | 2.0e-10 | 3.0e-7 | 1.0e-6 | 9.7e-7 |
| | | 1e-12 | 2.0e-12 | 1.5e-7 | 4.0e-8 | 1.4e-7 |
| | C | 1e-10 | 2.0e-10 | 2.0e-7 | 5.5e-8 | 2.0e-7 |
| | | −1e-10 | 2.0e-10 | 2.2e-7 | 1.5e-7 | 2.1e-7 |
| | | 1e-12 | 2.0e-12 | 9.4e-8 | 5.7e-8 | 8.3e-8 |
| full accuracy | Python | 1e-10 | 2.0e-10 | 4.4e-7 | 6.5e-7 | 6.3e-7 |
| | | 1e-12 | 2.0e-12 | 1.2e-7 | 9.1e-8 | 1.0e-7 |
| | C | 1e-10 | 2.0e-10 | 2.8e-6 | 1.2e-7 | 2.8e-6 |
| | | 1e-12 | 2.0e-12 | 1.1e-7 | 1.9e-7 | 2.0e-7 |

The Gaussian part scales exactly (by 2ε, since it goes as P²). The non-Gaussian parts (super-sample and connected) change by 1e-7 to 3e-6 of the diagonal, 1,000 to 100,000 times the input, and barely less when ε falls a hundredfold: not a linear response but discrete jumps, of the kind an adaptive step, a bracket, or a switch makes when an input moves at all (where in the code was not traced). The entries hit hardest are, in the C, γt diagonal entries with a large super-sample share (20–30% of the total) and, in the Python, w entries; 311 (Python) and 378 (C) of the 1,950 kept diagonal entries change by more than 1e-8. The Python–C differences (1.35e-7 at full accuracy, 2.2e-7 at `COV_LOW=1`, above) are inside both codes' own floors (Python 1.0e-7 to 9.7e-7, C 8.3e-8 to 2.8e-6), which answers the note above that at `COV_LOW=1` they are not all within the C builds' spread: The builds' spread underestimates the floor, which a change of 1e-12 in P already reaches.

**Tolerances it gives** for comparisons that are not bit for bit, each the larger of this floor and the C builds' spread: data vectors about 1e-13 (γt 1e-10, C_gs 1e-12), Δχ² far below 1e-10; the covariance's Gaussian part about 1e-13, its non-Gaussian parts about 3e-6 of √(C_ii C_jj) at full accuracy. Bit-for-bit checks (a kernel against its plain loop) stay as they are. In passing: The C's real-space `driver.py` ends with a segmentation fault (signal 11) after saving its vector, in both runs; the saved vectors equal those of Nov 13 bit for bit.

## Nov 19, 2026: the covariance's inverse kept on the NPY path

With the tables read from their binary copies, most of the real-space setup was linear algebra on DC1's masked covariance (2115 × 2115). Measured in a warm setup on the NPY path (one thread; two runs, on a machine shared with other jobs): 2.6–3.0 s in all, of which the imports 0.44–0.49 s, the table reads 0.04–0.09 s, the eigenvalue check of the correlation matrix 0.47–0.55 s, the solve 0.63–0.77 s, the residual check about 0.46–0.48 s (timed apart, on the same matrices), and the rest (the other setup calls, the covariance's fill, and the masking loops) about 0.6 s. On the NPY path, `IP_set_inv_cov` now keeps the inverse it computes in the tables folder once these checks have passed, keyed on the masked covariance's bytes and on the linear algebra (Conventions in the README: The NPY path), and a later setup loads it instead: Hashing the masked covariance takes 0.04–0.05 s and loading the copy (35.8 MB in real space, 20.2 MB in Fourier space) 0.06 s. The key includes the BLAS's thread settings because the solve's bits depend on them: With MKL, the inverse correlation matrix on one thread differs from the one on two threads by up to 2.3e-10 and from the one on four by up to 2.8e-10, and the eigenvalues differ too. The cluster interface's `IPCluster_set_inv_cov` inverts the same way but is not on DC1's paths, and is unchanged.

**Times** (warm setup, one thread, the code before and after alternated, two processes each; indicative, the machine shared with other jobs): real space 3.00 and 2.64 s before, 1.22 and 1.15 s after; `fourier_project.py` 1.63 and 1.84 s before, 0.96 and 0.93 s after.

**Checks.** `tests/test_npyio.py` has a new part, on DC1's real-space covariance in a fresh tables folder: The kept inverse is equal bit for bit to the one computed from the same masked covariance; the first setup on the NPY path solves and writes the copy, the second loads it without solving; the masked and squeezed covariance and inverse are the same bit for bit on the text path and on both; a changed mask and a changed covariance each miss; a copy cut short, one with an altered byte, and a missing one are each computed again and rewritten, with the same matrices. All equal, together with the earlier parts. The 36 vectors of Nov 18 (real space, `fourier_dv.py`, and `fourier_project.py`; `"3ab49b0"` and `"dc1"`; two parameter points; 3 rounds each) on the text path, on the NPY path with an empty tables folder, and again with the folder filled are all identical to the vectors before Nov 18's step, and the 24 χ² values of the real-space and `fourier_project.py` vectors (from the interface's `compute_chi2`) are identical on the three paths.

## Dec 3, 2026: the speed measures in both versions

Measured on one node of the Ohio Supercomputer Center's Cardinal cluster (Intel Xeon CPU Max 9470, under Red Hat Enterprise Linux 9; Python 3.13.18, NumPy 2.5.4, Numba 0.68.1 with TBB, and SciPy 1.18.1, as in the README's "Tested with," and GCC 13.2.0 for the C), not on the laptop of the sections above: The figures here compare with each other and with the C on the same node, not with those above. Every measure keeps the plain loop's operations in its order, and each was tried first on a small part (one call's saved arguments, or rows 0:40 of the covariance) and kept only where the results are the same bits; the plain loops stay as the reference.

**What changed**, in both versions (the object-oriented classes' `kernels/` and the legacy translation's kernels, the same texts where they are shared):

- *The data vectors:* the RSD clustering kernel in stages over a multipole's nodes (57.7 ms to 22.2 ms a call); the lensing efficiencies' tables with the distance read once a step (8.3 ms to 2.1 ms); the power spectrum's reads and the clustering integrand in passes (the logarithms, then the bilinear reads, then the exponentials); the three Limber sums (gs, ss, gg) and the non-Limber gs sum in two passes (README, Conventions: Sums in two passes; gs 6.3 ms to 3.0 ms a call, ss 6.4 ms to 2.9 ms); the Legendre sums in whole lanes; FFTLog's tables kept between calls, its remaining Python loops in kernels or as slices, its y grid computed once and copied (0.58 ms to 0.04 ms a call), and its forward and inverse transforms batched (README, Conventions: FFTs in batches); in the legacy package, the setters' element-by-element scans as array comparisons, the Limber nodes in a kernel, and the real-space vector read a pair at a time from its tables (about 1,850 calls a vector before).
- *The covariance:* the Mellin table; the Limber spectra's field windows filled once, in the array's own order (7.0 s to 2.2 s); the pair sums with four pairs advancing together (14.5 s to 4.7 s); the radial snapshot's distances and windows in one kernel (14.0 s to 1.3 s); the Gaussian blocks; the matter shells' power reader and their tree-level averages four pairs at a time (180 ms to 159 ms a call); the halo moments' two large kernels; the real-space operator and its recurrence coefficients in kernels; the non-Limber FFTLog's shared factors once per multipole (13.5 s to 10.7 s); the finiteness scan in chunks over threads; the Python copies and checks around the kernels as slices and array tests.
- `tests/dv_bench.py`, the steady data vector's benchmark, and new cases of `tests/test_kernels.py` for the new kernels.

**Times** (one thread unless said; the data vectors the median steady vector after the first in one process; single runs of the covariance at full accuracy):

| | The C | Before the measures | After |
|---|---|---|---|
| Real-space vector, the new classes | 0.336 s | 0.46 s | 0.233 s |
| Real-space vector, the legacy package | 0.336 s | 0.501 s | 0.259 s |
| Covariance, one thread | 279.1 s | 367 s | 209.5 s |
| Covariance, four threads | 88.6 s | 160.0 s | 71.6 s |

**What bounds the rest.** A real-space vector of the new classes spends 0.198 s of its 0.231 s in kernels (cProfile counts a kernel's time as its Python caller's), most of it in sums that keep the C's order and are already in vector instructions (the Legendre sums, the RSD kernel, the power reads, and the fill), and 19 ms in NumPy's FFT. In the covariance the largest kernels call the C library's `exp`, `log`, and `sin` once per element; NumPy's own `exp` is about five times as fast, but not the same bits. Tried and not kept, for no gain or for other bits: the Legendre sums in groups or with local sums; the power rows in passes inside the shells' kernel; the interpolation fill with gathered work rows; FFTLog's phase loop eight rows at a time; SciPy's FFT (README, Conventions: FFTs in batches).

**Checks.** After the last measures: both versions' six DC1 vectors (real space and Fourier space, `"3ab49b0"` and `"dc1"`) identical bit for bit to the references of Nov 20, 2026; the full `tests/test_kernels.py` on 1 and 4 threads, 232 outputs identical; the covariance at low accuracy through the legacy path, `Covariance` without a model, `covariance_from_forecast`, and after `activate()`, and at full accuracy through the legacy path on 1 and 4 threads and through `covariance_from_forecast`, each 11 arrays identical to the reference.

## Dec 8, 2026: the Fourier covariance and two options beyond DC1, against the C

Measured on one node of the Ohio Supercomputer Center's Cardinal cluster (Intel Xeon CPU Max 9470), with the versions of the Dec 3 section above. The covariance was run through the translation itself and through the classes of the branch `main`, which give the same figures; the two data vectors were run through the translation (the scripts named below) and through the classes, which agree with it within Δχ² 4.0e-25 and 3.9e-26.

**The covariance in Fourier space.** The covariance of DC1's E-mode bands (15 logarithmic bands from ℓ = 30 to 4000), with the forecast's survey and model as in real space: `tests/cov_run.py` with `COV_SPACE=fourier`, the C through the core's own forecast, each build on one thread; the table's figures are from `tools/cov_spread.py`, the χ² from `tools/cov_chi2.py`. All 1,575 rows and columns (the shear, galaxy-galaxy lensing, and clustering blocks; no mask); on the diagonal, max |frac| per probe, and over the whole matrix, max |ΔC_ij| / √(C_ii C_jj), each against the default build:

| Setting | Comparison | part | shear | galaxy-galaxy lensing | clustering | whole matrix |
|---|---|---|---|---|---|---|
| coarse (`COV_LOW=1`) | **pycosmolike** | Gaussian | 5.6e-15 | 1.8e-14 | 2.5e-14 | |
| | | non-Gaussian | 1.3e-7 | 1.2e-6 | 1.8e-6 | |
| | | total | 3.4e-8 | 2.7e-7 | 5.0e-7 | 5.0e-7 |
| | nofma | non-Gaussian | 1.3e-7 | 6.7e-7 | 5.7e-7 | |
| | | total | 3.4e-8 | 2.6e-7 | 4.6e-7 | 4.6e-7 |
| | O0 | non-Gaussian | 1.3e-7 | 6.7e-7 | 5.7e-7 | |
| | | total | 3.4e-8 | 2.6e-7 | 4.6e-7 | 4.6e-7 |
| | fastmath | non-Gaussian | 1.3e-7 | 7.0e-7 | 6.1e-7 | |
| | | total | 3.6e-8 | 2.7e-7 | 5.0e-7 | 5.0e-7 |
| full accuracy | **pycosmolike** | Gaussian | 5.8e-15 | 3.4e-14 | 5.1e-14 | |
| | | non-Gaussian | 2.5e-6 | 3.2e-5 | 4.2e-5 | |
| | | total | 1.2e-7 | 6.2e-7 | 2.0e-6 | 2.0e-6 |
| | nofma | non-Gaussian | 3.8e-7 | 5.1e-6 | 6.9e-6 | |
| | | total | 5.6e-8 | 4.0e-7 | 7.7e-7 | 7.7e-7 |
| | O0 | non-Gaussian | 3.6e-7 | 4.9e-6 | 6.8e-6 | |
| | | total | 6.4e-8 | 4.6e-7 | 8.9e-7 | 8.9e-7 |
| | fastmath | non-Gaussian | 3.1e-7 | 2.8e-6 | 3.6e-6 | |
| | | total | 3.6e-8 | 2.6e-7 | 5.1e-7 | 5.1e-7 |

At the coarse setting, the whole matrix is within the spread of the C's builds, and the non-Gaussian diagonal within about three times it, as in real space at that setting. The Gaussian parts agree to rounding at both settings (at most 5.1e-14, against at most 8e-15 between the builds, whose Gaussian rows the table leaves out). At full accuracy, the non-Gaussian diagonal differs by six to seven times the builds' spread, and the whole matrix by about twice it, where real space is within the spread. On a χ² (1,000 vectors drawn from the C's covariance, χ² about 1,571), the Python's covariance moves it by at most 1.3e-4 (8e-8 relative) at full accuracy, against at most 1.6e-5 between the builds; at the coarse setting, by 1.3e-5 against 9e-6 to 1.4e-5.

**Where the difference at full accuracy comes from** (`tests/cov_trace.py`, `tests/cov_trace_compare.py`). One radial shell of the 672, shell 443 (a = 0.674). There the halo model's integral I11 (the biased moment of one halo profile, which the two-halo terms and the super-sample response use), which the C extrapolates with Wynn's epsilon algorithm (`halo_wynn_cov`, `cosmolike/covariances/halo_cov.c`), depends on rounding in its partial sums. I11 at that shell, largest relative difference over k from the O0 build: nofma 1.2e-8, the default build 1.1e-4, fastmath 7.0e-5, and the translation 6.9e-4, the largest at the same k in every run. On the other shells traced (0 to 103, 328 to 335, 440 to 447, and 600 to 607), the translation's I11 agrees with the O0 build's to 6e-9 or better, as does the nofma build's (the default and fastmath builds were traced on shell 443's batch of eight shells only, where they agree to 5e-9 and 6e-9). The C's comment on the function describes the case: "A growing correction can signal a pole in the extrapolation: then a tiny change in a partial sum produces a large change in I11." The other stages agree: the linear power and the tree-level angular averages to rounding, and the pair moments of the halo integrals to 2e-14. The super-sample response, which takes I11, differs at shell 443 by 5.1e-4 (the default build by 8.3e-5, nofma by 3.6e-5, each from the O0 build) and agrees on the shell before it to 1e-6; the projected trispectrum that enters the connected part agrees with nofma's to 6e-8 of its diagonal on every shell but 443 (5.4e-3) and 671 (1.1e-7). So the difference is the size that the C's method gives to rounding at that shell, where the C's own builds differ by 1e-4, and not a translation error; a change that removed it would depart from the C. The partial sums inside the C function were not compared, and why real space does not show it was not run.

**The halo model's intrinsic alignments** (`tests/halo_ia_vector.py`; `include_halo_IA`; the real-space vector at the Fisher paper's maximum-likelihood point, with galaxy-galaxy lensing in Limber, which the option requires, and the Roman project's test values of its parameters). Against the C, the same inputs through the C's interface (`set_nuisance_ia_halo`), under DC1's covariance on the mask's kept entries: the whole vector Δχ² 7.35e-10, at most 5.8e-6 of an error bar, as for the same vector without the option (7.29e-10, 5.8e-6), which is ξ± at the smallest angles, the Legendre derivatives of Nov 14 (above). The C's builds differ from the default build by Δχ² 7.4e-21 to 1.9e-20. The option's own effect (the vector with it minus the vector without it, in each code), the Python against the C: Δχ² 2.9e-13, at most 2.1e-7 of an error bar, all in ξ± (the largest difference over the shift's largest entry: ξ+ 1.6e-8, ξ− 8.9e-8), the Legendre derivatives again; in γt and w, 1.1e-12 and 2.7e-12, the same as between the C's O0 and default builds.

**The HOD galaxy spectra** (`include_HOD_GX`, with Limber galaxy-galaxy lensing and clustering, which CosmoLike requires with them; the Coupon et al. (2012) fits that `set_HOD` holds for lens bins 1 to 5, the fifth bin's repeated for bins 6 to 8; the same HOD given to the C through `set_nuisance_hod`). In γt and w, where the HOD enters, under DC1's covariance on the mask's kept entries (the difference in γt and w alone, with the inverse of the whole kept covariance; `tests/hod_gx_vector.py` prints this measure and the one under the two blocks' own covariance), Δχ² and the largest difference in error bars against the default build: the Python 2.9e-20 and 1.7e-11, against 1.2e-21 and 4.1e-12 (nofma), 2.4e-20 and 7.5e-12 (fastmath), and 2.8e-20 and 1.5e-11 (O0); with the mass function of Tinker et al. (2008) in place of the default (Tinker et al. 2010), 4.1e-20 and 2.8e-11 against the O0 build's 4.0e-20 and 1.3e-11. So in Δχ² the Python is at the edge of the spread of the C's builds (2.9e-20 against up to 2.8e-20), and its largest difference is up to about twice the largest between builds. ξ± differ by the Legendre derivatives, Δχ² 7.3e-10, as without the HOD.

**Two inputs the C does not guard, and the translation follows.** With `nuisance.IA = IA_NLA_LF` (NLA with a luminosity function) and every input of the model set, the C stops at the first data vector with a shear probe, with "IA_NLA_LF TT not supported" (`cosmolike/IA.c`, `IA_A2_Z1Z2`): The shear and galaxy-galaxy lensing spectra evaluate the tidal-torquing amplitude under NLA as well (`cosmolike/cosmo2D.c`). The translation stops at the same place, so no data vector with this model can be compared. The amplitude itself, `A_IA_Joachimi`, agrees with the C's to 7.8e-6 (relative) over 400 redshifts from 0.05 to 3.2, the largest near z = 0.1, where the C's builds agree to 5e-15 (`tests/ia_luminosity_function.py`): GSL's incomplete gamma function of a negative order at small arguments is several 1e-6 from the exact value (5.8e-6 at Γ(−0.23, 1e-4)), and `gsl.py`'s agrees with a 30-digit check to rounding. And `init_accuracy_boost` (`cosmolike/generic_interface.cpp`) takes an accuracy boost of 0 without a check, in the C as in the translation, which then stops at setup with an `IndexError`; the C was not run with it.

**Three functions called directly** (`tests/kernels_vs_c.py`, through ctypes). `gaussian_wick_cov` in 200 random cases and `gaussian_noise_pair_cov` in 2,000 are identical bit for bit to the C's builds without fused multiply-adds (nofma and O0); against the default build, which fuses the Wick sum's products, `gaussian_wick_cov` differs in 187 of the 200 cases and `gaussian_noise_pair_cov` in none. `csin_sincos` against glibc's `csin`, at 4,004 arguments (2,032 of them past the overflow of sinh), with the signs of zero and of infinity compared: 56 differ.

**One difference found on Dec 3, 2026, with TATT.** At the Fisher paper's maximum-likelihood point with TATT intrinsic alignments, the translation's real-space vector differs from the C's, beyond DC1's own ξ± difference, by up to 1.6e-5 of an error bar (with A2 alone 1.7e-5, with B_TA alone 3.9e-6), at an entry of ξ where TATT nearly cancels the signal; the C's O0 and nofma builds differ from the default build by 7.3e-6 there, so the A2 term is about twice the spread away. Given the same alignment table through `IA_code` 1, the translation agrees with the C to DC1's own difference, so the gap is in its computation of the FAST-PT alignment table; not traced further. The option test of Nov 18 (above) found TATT within the spread at other parameters.

## Dec 17, 2026: the baryonic library through HDF5, against the C

`tests/baryons_hdf5.py` loads scenarios of the Roman Fourier project's library `baryons_logPkR.h5` through the two-string `init_baryons_contamination(sim, allsims)` (the C's `init_baryons_from_hdf5_file`; the translation's `legacy/hdf5.py` with h5py 3.16.0), then computes the masked real-space vector at the Fisher paper's maximum-likelihood point, in the C's default and O0 builds and in the translation. Five scenarios (antilles-2, antilles-250, BAHAMAS-1, owls_AGN-3, and TNG100-1), each in its own process: The translation's vectors differ from the default build's by at most 4.7e-14 in γt and 3.5e-14 in w (relative to each block's largest value), within the builds' spread, and in ξ+ and ξ− by 1.1e-8 and 1.2e-7 (2.2e-7 and 3.9e-6 of an entry), the Legendre-derivative difference of the vector without baryons (Nov 14, 2026, above). Loaded one after another in one process, every scenario returns the first one's vector, bit for bit, in both C builds and in the translation: A scenario's loading does not redraw the cache key (the documentation site's `cosmolike/baryons.c`, suspected bug 3), so the script runs one scenario a process.

## Summary

The Python–C gaps are within the spread of the C's own builds for the data vectors in both spaces (the Fourier project's own assembly included), except ξ± at the smallest angles since `gsl.py` was rewritten (up to 2.6e-6, Δχ² 7e-10, from the C's Legendre derivatives near x = 1; Nov 14 above), and γt entries up to 4.1e-12 against a spread of 6.2e-14 between the builds without fused multiply-adds (cause not settled), and for the real-space covariance at full accuracy, Gaussian and non-Gaussian, in every block; at the coarse setting the covariance differs by up to about three times the spread. The Fourier-space covariance (Dec 8, 2026), at the coarse setting, is within the spread over the whole matrix and within about three times it on the non-Gaussian diagonal; at full accuracy its non-Gaussian diagonal differs by six to seven times the spread, from one radial shell where the C's extrapolation of a halo-model integral depends on rounding (a χ² of about 1,571 moves by at most 1.3e-4). Today's core differs from the 2025 challenge vectors through two deliberate changes and two inputs, not a bug; the bisection (Nov 14) found four more deliberate code changes, and the highest lens bin's C_gg (Nov 15) an input and one more, the repeated z = 3.0 node of the 2025 distance grid and the 2025 Limber rules, all now switched by `"dc1"`, which reproduces the Fisher paper's vectors to Δχ² 0.0006 in real space and 0.0008 in Fourier space: not to rounding, the remainder the untraced differences of an Aug 2025 squash commit, a known limit. With the Numba kernels (Nov 15), the real-space vector takes 1.1 s after a 4.2 s setup on one thread, against 0.5 s and 4 s for the C, identical bit for bit to the plain loops'. With the covariance's further kernels and parallel loops (Nov 17–18), the full covariance takes 242.7 s on four threads (1,414 s on one thread on Nov 13; the C 308 s on seven), and a full-accuracy block 280.7 s on one thread against the C's 217.6 s (3.6 times before, 1.29 times now), every output identical bit for bit to the serial code's on 1, 4, and 8 threads; the last bits by which it differs from the Nov 13 run (at most 5.3e-14 of √(C_ii C_jj)) were already in the commit of Nov 14, most likely from the rewritten `gsl.py`. Outside DC1's paths (Nov 18) everything runs that has its inputs and bindings, and agrees with the C within the C builds' spread, except the known Legendre difference (in the real-space derivatives and the options' ξ± shifts) and differences of a few rounding steps from `gsl.py`'s complex log Gamma (through σ²), accepted; `reset_bary_struct()` takes no effect until a cache key changes, in the C as in the Python (`cosmolike/baryons.c`, suspected bug 3). The slowest paths there now have kernels (the HOD vector 180 s → 12.4 s, `RF_w_ks_tomo` 276 s → 2.8 s, the real-space derivatives' first calls 72–93 s → 6.8–9.8 s). On Dec 3, 2026, on a cluster node, further measures in both versions brought the real-space vector to 0.233 s in the new classes and 0.259 s in the legacy package (the C 0.336 s), and the full covariance to 209.5 s on one thread and 71.6 s on four (the C 279.1 s and 88.6 s), every result bit for bit as before.
