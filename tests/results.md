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

**At full accuracy** (the settings of the C runs above), the Python run with the Numba kernels takes 1,414 s on one thread (saved to `covpy/cov_full_py.npz`; the C references are `out/cov_c-default_real_ml.npz` and `cov_c-O0_real_ml.npz`). Compared with `cov_compare.py` over the mask's entries: the Gaussian diagonal (max / median fractional), the non-Gaussian diagonal (likewise), and the whole matrix in units of $\sqrt{C_{ii}C_{jj}}$ (max / median).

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
| w | The z grid of P(k, z): today's at refinement 1 is coarser than converged; the challenge carries the 2025 grid | runs on both grids | 0.28 → 0.097 |
| C_gg (1.63) | The z grid of P(k, z) | refinement 1 → 4 | 1.63 → 0.35 (0.32 on the 2025 grid) |
| C_gg | CAMB 2.0.5 against 1.5.9 | same grids, both CAMB versions | 0.32 → 0.094 |

None of these is a bug in today's core: two are deliberate model and accuracy changes, recorded in their commits, and two are inputs (the z grid, the CAMB version). Not settled: with identical inputs, today's core at the 1% tolerance still differs from the 2025 core by Δχ² 0.027 in w (smooth, growing with angle), and today's Limber C_gg differs from 2025's by 0.05 (integration accuracy ruled out). Not settled; a bisection between the June 2025 code and 3ab49b0 is planned; until then no commit is identified. A side finding: At the real-space DC1 maximum-likelihood point (massive neutrinos, m_ν = 0.06 eV), `pk_z_refinement` 1 against 2 moves the vector by Δχ² 0.076 under the challenge's covariance; the likelihood's comment gives "at most 0.004" for the same change, and the two numbers were not measured at the same point.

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

The two residuals named above remain: w (Δχ² 0.027) and C_gg (0.050). Not settled; a bisection between the June 2025 code and 3ab49b0 is planned; until then no commit is identified.

The switches checked against the C: Today's C with the same settings (a copy of the core rebuilt at the 0.01 tolerance, `adopt_limber_gs` = 1, the same inputs) gives the same Δχ² against the paper (0.044; w 0.027), and pycosmolike's `"dc1"` vector differs from it as the Python differs from the C on Nov 14 (γt and w within 6.1e-14; ξ± up to 2.6e-6 at the smallest angles, from `gsl.py`; Δχ² 7.3e-10). In Fourier space, pycosmolike's `"dc1"` vector equals the O0 build's Limber assembly on the same inputs (C_EE and C_gg identical, C_gs within 4.4e-16), and the Fourier project's own assembly in Python (`fourier_project.py`) under `"dc1"`, with the likelihood's flags for non-Limber C_gs and C_gg, gives the Limber vector (C_gs and C_gg identical, C_EE within 4.4e-16).

## Summary

The Python–C gaps are within the spread of the C's own builds for the data vectors in both spaces (the Fourier project's own assembly included), except ξ± at the smallest angles since `gsl.py` was rewritten (up to 2.6e-6, Δχ² 7e-10, from the C's Legendre derivatives near x = 1; Nov 14 above), and γt entries up to 4.1e-12 against a spread of 6.2e-14 between the builds without fused multiply-adds (cause not settled), and for the covariance at full accuracy, Gaussian and non-Gaussian, in every block; at the coarse setting the covariance differs by up to about three times the spread. Today's core differs from the 2025 challenge vectors through two deliberate changes and two inputs, not a bug.
