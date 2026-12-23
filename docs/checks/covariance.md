# The covariance

## The current result

DC1's covariance at low and at full accuracy is a frozen reference of [`tests/test_references.py`](../../tests/test_references.py), kept as the SHA-256 of each array's bytes: The classes give it bit for bit. The classes' limit against the translation is: the covariance's elements within 5e-4 relative, its effect on a χ² within 3e-5, and its Gaussian part within 1e-12; with the vectorized exponential, the covariance's Gaussian and super-sample parts the same bytes, the connected part's largest relative difference 1.0e-13, the effect on a χ² 3.8e-9 ([`docs/checks/real-space.md`](real-space.md), Dec 3, 2026). Against the C, the Python–C gaps are within the spread of the C's own builds for the covariance at full accuracy, Gaussian and non-Gaussian, in every block; at the coarse setting the covariance differs by up to about three times the spread. The covariance in Fourier space (the E-mode bands) is a frozen reference at low accuracy; the classes give the translation's connected part to 3e-17 of its largest entry (the total to 3e-19), its Gaussian and super-sample parts the same bytes, and differ from the C by about the spread of the C's builds at low accuracy and by up to six to seven times it at full accuracy on the non-Gaussian diagonal, from one radial shell where the C's extrapolation of the halo-model integral I11 depends on rounding; a χ² of about 1,571 moves by at most 1.3e-4 (8e-8 of its value), against 1.6e-5 between the C's builds (The covariance in Fourier space, below). The covariance can follow the data vector's own model at any point; with the forecast's choices it is the forecast's bit for bit, its alignments in the Gaussian part are its largest difference from the forecast (KL divergence 3.1), and at 14 points moved one parameter at a time it is frozen, and agrees with the core's forecast within about twice the builds' spread, three orders of magnitude inside the band of the core's own accuracy setting (Dec 16, 2026, below).

## Dec 22, 2026: measures without a data vector, and the change between cosmologies

[`dev/cov_measures.py`](../../dev/cov_measures.py) compares two covariances C and C₀ by tr(C⁻¹ C₀)/N − 1 and by the extreme eigenvalues of C relative to C₀, which bound the relative error of any χ² and of any parameter's variance. At three cosmologies (Planck's, DES Year 3's, and Planck's with σ8 lowered), at full accuracy, in real space:

| Point | Comparison with the C (default) | Trace measure, scale cuts | Eigenvalues minus 1, scale cuts | Every entry |
|---|---|---|---|---|
| Planck | the classes | −3.3e-12 | −1.1e-7 to 1.1e-7 | −1.4e-7 to 1.5e-7 |
| Planck | the C, `-O0` | −6.4e-12 | −1.1e-7 to 1.3e-7 | −1.5e-7 to 1.6e-7 |
| DES Year 3 | the classes | 1.5e-12 | −1.4e-8 to 1.2e-8 | −1.5e-8 to 1.2e-8 |
| DES Year 3 | the C, `-O0` | −3.4e-13 | −2.3e-8 to 2.3e-8 | −4.4e-8 to 3.3e-8 |
| σ8 lowered | the classes | 2.0e-13 | −6.5e-10 to 3.9e-10 | −1.5e-9 to 7.5e-10 |
| σ8 lowered | the C, `-O0` | −7.9e-14 | −9.7e-10 to 1.1e-9 | −1.6e-9 to 1.6e-9 |

The change of the covariance from Planck's point, up to 0.70 (DES Year 3) and 0.94 (σ8 lowered) of √(C_ii C_jj), agrees with the C's change within 2.4e-8 in each element, and within 1.8e-8 and 9.8e-9 for the whole matrix, relative (norms of the changes whitened by the C's covariance at Planck's point). Two builds of the C agree within 2.9e-8, 2.0e-8, and 1.1e-8.

## Dec 22, 2026: the tidal response, and the long mode's variance, as options

The choice `tidal: "tree_level"` adds the response to the long mode's tidal field in the Limber limit, (8/7 − d ln P/d ln k) P/6 per shell, to the super-sample part; `long_mode` takes the long mode's variance from a disk on the flat sky or from the full sky over the sky fraction, in place of the footprint's angular power. The ratios to the default, at DC1's assumed truth and full accuracy: of the super-sample diagonal, the median of the kept entries (ξ+, ξ−, γt, w; or C_EE, C_gs, C_gg), and of the marginalized errors, with the photo-z and calibration priors of the challenge ([`dev/super_sample_forms.py`](../../dev/super_sample_forms.py)).

| Space | Choice | Super-sample diagonal | σ(Ω_m), 3x2pt | σ(σ8), 3x2pt | σ(Ω_m), shear | σ(σ8), shear |
|---|---|---|---|---|---|---|
| Real | `tidal` | 1.28, 1.29, 1.36, 0.92 | 1.033 | 1.009 | 1.022 | 1.009 |
| Real | `flat_sky` | 1.00, 1.01, 1.01, 1.01 | 1.001 | 1.000 | 1.000 | 1.000 |
| Real | `full_sky` | 0.50, 0.35, 0.14, 0.13 | 0.912 | 0.969 | 0.956 | 0.985 |
| Fourier | `tidal` | 1.29, 1.35, 1.12 | 1.058 | 1.009 | 1.028 | 1.011 |
| Fourier | `flat_sky` | 1.01, 1.01, 1.02 | 1.001 | 1.000 | 1.000 | 1.000 |
| Fourier | `full_sky` | 0.35, 0.13, 0.13 | 0.898 | 0.976 | 0.948 | 0.984 |

The tidal term's effect on ξ± is close to the curved-sky calculation's below, on the cap (1.25 and 1.27, at another point); for γt and w, whose lenses are narrow in distance, the Limber limit of the long mode is not accurate (Dec 17, below), and the option inherits it. The full-sky form keeps the monopole alone, whose scale is the distance itself, and so misses most of the variance on a footprint of 2415 deg². The flat disk stays within 2% of the cap; its integral reads the power at each multipole of its own rule, so that it holds on nearby shells too, where the power turns over below the first multipole.

## Dec 22, 2026: the challenge's covariance files, reproduced

The challenge's two covariance files (`cov_dc1`, made with CosmoCov) differ from the package's covariance at the data vectors' model by up to a factor of 2 in a Gaussian variance, and by more in the non-Gaussian ones. The cause is their inputs and their recipe, not an error of either code. The challenge's READMEs give the area and the densities; the other inputs are inferred here, as those at which the Gaussian column follows bin by bin:

- **The cosmology:** in both files, near Planck 2015's (Ω_m = 0.3156, σ8 = 0.831, n_s = 0.9645, H0 = 67.27), also in real space, whose data vector has Ω_m = 0.25.
- **The lens biases:** 1.3 + 0.1 i (real) and 1.4 + 0.1 i (Fourier), i = 0 to 7, not the data vectors' (1.18 to 3.44).
- **The shape noise:** 0.26 per component (real), as the package takes it; 0.279 (Fourier), the value of CosmoCov's own example for DES Year 3.
- **The non-Gaussian column:** the super-sample part alone, without the connected part, with CosmoCov's response (47/21 − (1/3) d ln P/d ln k) P, the slope that of today's nonlinear power at every redshift, and the counts' mean taken off shell by shell, −2 b P for clustering and −b P for galaxy–shear.

Each of these is an option now, and `choices="cosmocov"` is the recipe. [`dev/covariance_file.py`](../../dev/covariance_file.py) goes from the data vector's model to the files, one setting at a time, each row keeping the ones above it: the medians of the file's variances over the package's in the kept entries (ξ+, ξ−, γt, w; or C_EE, C_gs, C_gg), and how far a fit with the package's covariance lies from one with the file's, in units of the error of Ω_m / σ8, for data that scatter as the file says (31 parameters, the challenge's priors); full accuracy.

**Real space**

| Setting | Gaussian | Non-Gaussian | Fit's distance, Ω_m / σ8 | Reported σ(Ω_m), over the file's |
|---|---|---|---|---|
| the data vector's model and point | 1.46, 1.19, 1.09, 0.51 | 0.95, 1.30, 0.07, 0.00 | 0.63 / 0.55 | 0.957 |
| no alignments, Limber, no RSD, band averages | 1.38, 1.18, 1.08, 0.58 | 0.95, 1.30, 0.07, 0.00 | 0.63 / 0.55 | 0.951 |
| the file's cosmology | 0.95, 0.96, 0.82, 0.74 | 0.47, 0.55, 0.06, 0.00 | 0.55 / 0.50 | 1.157 |
| the file's biases | 0.95, 0.96, 0.96, 1.00 | 0.47, 0.55, 0.07, 0.00 | 0.27 / 0.20 | 1.032 |
| the file's shape noise | 0.95, 0.96, 0.96, 1.00 | 0.47, 0.55, 0.07, 0.00 | 0.27 / 0.20 | 1.032 |
| no connected part | 0.95, 0.96, 0.96, 1.00 | 0.78, 0.76, 0.22, 1.28 | 0.25 / 0.19 | 1.005 |
| the tree-level response, today's slope | 0.95, 0.96, 0.96, 1.00 | 0.97, 0.93, 0.29, 1.28 | 0.15 / 0.14 | 1.029 |
| the counts' mean shell by shell | 0.95, 0.96, 0.96, 1.00 | 0.97, 0.93, 1.00, 0.96 | 0.15 / 0.15 | 1.026 |
| a disk on the flat sky | 0.95, 0.96, 0.96, 1.00 | 0.97, 0.92, 0.99, 0.95 | 0.15 / 0.15 | 1.027 |

**Fourier space**

| Setting | Gaussian | Non-Gaussian | Fit's distance, Ω_m / σ8 | Reported σ(Ω_m), over the file's |
|---|---|---|---|---|
| the data vector's model and point | 1.21, 1.06, 0.93 | 0.35, 0.05, 0.05 | 0.67 / 0.66 | 1.072 |
| no alignments, Limber, no RSD, band averages | 1.17, 1.07, 0.95 | 0.35, 0.05, 0.05 | 0.67 / 0.65 | 1.068 |
| the file's cosmology | 1.14, 1.04, 0.93 | 0.33, 0.04, 0.05 | 0.67 / 0.65 | 1.081 |
| the file's biases | 1.14, 1.09, 1.03 | 0.33, 0.05, 0.09 | 0.32 / 0.26 | 0.955 |
| the file's shape noise | 1.02, 1.03, 1.03 | 0.33, 0.05, 0.09 | 0.32 / 0.25 | 0.963 |
| no connected part | 1.02, 1.03, 1.03 | 0.49, 0.11, 1.01 | 0.36 / 0.29 | 0.920 |
| the tree-level response, today's slope | 1.02, 1.03, 1.03 | 0.60, 0.17, 1.02 | 0.26 / 0.09 | 1.030 |
| the counts' mean shell by shell | 1.02, 1.03, 1.03 | 0.60, 0.65, 0.66 | 0.15 / 0.07 | 1.050 |
| a disk on the flat sky | 1.02, 1.03, 1.03 | 0.59, 0.65, 0.65 | 0.15 / 0.07 | 1.051 |

**What is left.** In Fourier space, the Gaussian part alone is reproduced to 0.013 of the error of Ω_m; the super-sample part of the file is the package's times one factor, 0.587, the same for every pair, multipole, and redshift of cosmic shear within 0.7%, which neither the challenge's README nor CosmoCov's public code explains (a disk of 3,900 deg² in place of the challenge's 2,415 would give it within 1%); with the factor, the distance is 0.06. In real space, the file's Gaussian variances of ξ± and γt are 4% to 5% below the package's in the median, and those of ξ+ with the first source bin about 20% below at the largest angles (up to 23%); the Gaussian parts put the two fits 0.075 of the error apart. The cause of these differences was not looked for further. The package's low accuracy is not enough for ξ− at the smallest angle, where its super-sample part is a tenth of the full accuracy's. The test at low accuracy is [`tests/cov_choice_sets.py`](../../tests/cov_choice_sets.py).

**The response held.** `super_sample: "response_held"` keeps the super-sample part's responses of the first point computed, and moves the long mode's variance and the shells' volumes alone. From DC1's maximum-likelihood point to Ω_m + 0.01 (low accuracy, massless neutrinos), the median super-sample variance changes by −4% with the response held and by +23% with it following.

## Dec 22, 2026: what the coarse accuracy leaves out, and an accuracy between

The coarse accuracy (`low=True`) lowers five settings. Each was turned back, or lowered alone, in DC1's real-space covariance, and the errors of 31 parameters taken from it, with the challenge's priors. The changes are against full accuracy (σ(Ω_m) = 0.00415); "scatter" is the standard deviation of the difference between the two best estimates of Ω_m or A_s over noisy vectors, in units of the error (the worse of the two).

| Setting | σ(Ω_m) / full | Scatter |
|---|---|---|
| Coarse (`low=True`) | 0.935 | 0.23 |
| Full, with only the multipoles cut at 4,096 (`ell_max`) | 0.934 | 0.22 |
| Full, with only 31 non-Gaussian intervals | 1.007 | 0.02 |
| Full, with only the mask, the power's sampling, or the non-Limber sum lowered | 1.000 | below 0.001 |
| Coarse, with the multipoles to 100,000 | 1.006 | 0.02 |
| Coarse, with 127 non-Gaussian intervals | 0.934 | 0.22 |
| Coarse, with the multipoles to 100,000 on nodes and 63 intervals (`low="middle"`) | 1.001 | 0.005 |

So the cut of the multipoles makes the error, alone. The smallest angle of DC1's bins needs multipoles well above 4,096: The variances of ξ− and γt there fall by up to 12%, in the Gaussian and the super-sample parts. On nodes (every multipole to 300, then 400 per decade), the sums to 100,000 cost little.

The README's example, with three parameters and no priors, loses more by the coarse accuracy: Its σ(Ω_m) is 0.859 of the full accuracy's, the 14% that the README quotes.

In Fourier space the bands set the multipoles, and the intervals of the non-Gaussian parts make the error instead: 31 of them put σ(Ω_m) off by 1.0% and the bias of the first lens bin's by 1.8%, 63 by 0.5% and 0.7%, 95 by 0.1% and 0.2%.

[`tests/cov_accuracy.py`](../../tests/cov_accuracy.py) holds the result, for DC1 in both spaces: Every error of `low="middle"` is within 0.3% of full accuracy's, and every variance within 1%. On one busy node with two threads, it took 61 s where full accuracy took 246 s in real space; on one thread, 79 s against 145 s in Fourier space.

## Dec 22, 2026: the covariance expanded around a point, and cheaper ways to follow the cosmology

`CovarianceExpansion` ([`fisher.py`](../../pycosmolike/fisher.py)) expands the covariance, or its inverse, to first or second order. [`dev/expansion_check.py`](../../dev/expansion_check.py) compares it with covariances computed directly, at DC1's real-space point, full accuracy, and scale cuts, with Ω_m and A_s moved against each other by (0.005, −0.05), (0.012, −0.12), and (0.04, −0.3): 1.2, 3, and 10 of the error of Ω_m (0.0040). Per form, the mean change of the χ² of data drawn at the offset point (1950 entries), the change of ln det C, and the extreme eigenvalues of the form relative to the covariance, which bound the relative error of any one variance; the mean change alone does not, since errors of opposite sign cancel in it:

| Form | 1.2 errors | 3 errors | 10 errors |
|---|---|---|---|
| Held at the center | 20.7, −20.2; 0.8452 to 1.115 | 48.4, −45.3; 0.6751 to 1.295 | 214, −174; 0.2873 to 2.108 |
| C, first order | −0.371, 0.372; 0.9829 to 1.003 | −2.19, 2.22; 0.9096 to 1.015 | −5.45, 8.65; 0.2896 to 1.123 |
| C, second order | −0.0111, 0.0111; 0.9997 to 1 | −0.15, 0.15; 0.9954 to 1.003 | −2.94, 3.04; 0.8216 to 1.05 |
| Inverse, first order | −1.54, 1.54; 0.9997 to 1.024 | −8.93, 9.03; 0.9984 to 1.171 | not positive definite |
| Inverse, second order | 0.0448, −0.0448; 0.9987 to 1 | 0.614, −0.613; 0.9804 to 1.001 | 30, −27.8; 0.4656 to 1.017 |
| Gaussian part alone moved | 0.472, −0.457; 0.8879 to 1.024 | 1.09, −1.01; 0.7603 to 1.058 | 4.71, −3.65; 0.4031 to 1.169 |
| Connected part alone held | 0.249, −0.246; 0.9686 to 1.011 | 0.552, −0.54; 0.9312 to 1.029 | 2.06, −1.92; 0.7778 to 1.088 |
| Variances alone moved, correlations held | −32.6, 33.8; 0.7847 to 1.261 | −71.5, 77.8; 0.5679 to 1.716 | −229, 303; 0.1975 to 4.786 |

- In this direction, expanding C changes the mean χ² four times less than expanding its inverse, at either order (in the opposite sense, 4.7 and 2.7 times at 3 errors); in others, at 3 errors, 1.4 to 3.4 times less at first order, and 4 to 37 at second. The two miss in opposite ways: C's expansion makes some variances too small (by 9% at 3 errors, first order), and the inverse's makes some too large (by 17%). At 10 errors, C's first order makes one direction's variance as small as the covariance held at the center does (0.29 of the true one).
- In `VaryingCovarianceLikelihood`, an expansion of the inverse takes `precision=True` and the likelihood's mask as its `keep`; another combination is refused.
- Moving the variances alone, with the correlations held, is worse than holding the whole covariance.
- The rescaling C_ij → C_ij (d_i/d_i⁰)(d_j/d_j⁰) by the ratio of the data vectors fails (eigenvalues from 2e-5 to 1e3), since some entries pass near zero.
- The other direction, and each parameter alone, are in the script's output.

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

**Against the challenge's CosmoCov file** (reproduced since: Dec 22, 2026, above). Not a reproduction: The core's forecast is a different model (its README: massless neutrinos, zero-IA Limber SSC and connected parts, a spherical-cap footprint), and CosmoCov's survey inputs beyond the challenge's README (the σ_e convention, the lens density) are not known here. With that, the ratios C / CosmoCov of the diagonal, kept entries, percentiles 5 / 50 / 95: ξ+ total 0.70 / 0.79 / 0.91; ξ− 0.59 / 0.86 / 0.99; γt 0.71 / 1.02 / 2.14; w 0.96 / 1.87 / 10.8; the non-Gaussian parts of γt and w differ in sign.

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

**At full accuracy** (the settings of the C runs above), the Python run with the Numba kernels takes 1,414 s on one thread (the C references are `out/cov_c-default_real_ml.npz` and `cov_c-O0_real_ml.npz`). Compared with [`cov_compare.py`](../../dev/cov_compare.py) over the mask's entries: the Gaussian diagonal (max / median fractional), the non-Gaussian diagonal (likewise), and the whole matrix in units of $\sqrt{C_{ii}C_{jj}}$ (max / median).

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

The covariance of DC1's E-mode bands (15 logarithmic bands from ℓ = 30 to 4000, `Covariance.compute(space="fourier")`), the forecast's survey and model as in real space, with the band operator (2ℓ+1)/N_band of `operators_cov.c`'s `bandpower_operator_cov` ([`_translated/cosmolike/covariances/operators_cov.py`](../../pycosmolike/_translated/cosmolike/covariances/operators_cov.py)). The C runs through the core's own forecast (`compute_forecast` with `space="fourier"`), each build on one thread. All 1,575 rows and columns (the shear, galaxy-galaxy lensing, and clustering blocks; no mask); on the diagonal, max |frac| per probe, and over the whole matrix, max |ΔC_ij| / √(C_ii C_jj):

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

**Against the challenge's CosmoCov file** (`data_challenge1_fourier_medium/cov_dc1`, 1590 × 1590, at full accuracy; its rows matched by probe and bins, the pair (6, 0) of galaxy-galaxy lensing left out as DC1's forecast leaves it out). The bands are the same (the file's band centers are the arithmetic means of the band edges, where the forecast gives a mode-weighted center: 36.0 against 35.1 for the first band). As in real space, not a reproduction (a different model and survey inputs unknown then; Dec 22, 2026, above, has them). The ratios forecast / CosmoCov of the diagonal, percentiles 5 / 50 / 95: shear Gaussian 0.47 / 0.57 / 0.72, total 0.50 / 0.64 / 0.73; galaxy-galaxy lensing total 0.54 / 0.79 / 1.70; clustering total 0.53 / 1.24 / 6.37; the non-Gaussian parts of galaxy-galaxy lensing and clustering 4.1 / 20 / 301 and 5.0 / 23 / 218 times CosmoCov's, of the same sign.

## Nov 19, 2026: the covariance's inverse kept on the NPY path

With the tables read from their binary copies, most of the real-space setup was linear algebra on DC1's masked covariance (2115 × 2115). Measured in a warm setup on the NPY path (one thread; two runs, on a machine shared with other jobs): 2.6–3.0 s in all, of which the imports 0.44–0.49 s, the table reads 0.04–0.09 s, the eigenvalue check of the correlation matrix 0.47–0.55 s, the solve 0.63–0.77 s, the residual check about 0.46–0.48 s (timed apart, on the same matrices), and the rest (the other setup calls, the covariance's fill, and the masking loops) about 0.6 s. On the NPY path, `IP_set_inv_cov` now keeps the inverse it computes in the tables folder once these checks have passed, keyed on the masked covariance's bytes and on the linear algebra ([`docs/conventions.md`](../conventions.md), The NPY path), and a later setup loads it instead: Hashing the masked covariance takes 0.04–0.05 s and loading the copy (35.8 MB in real space, 20.2 MB in Fourier space) 0.06 s. The key includes the BLAS's thread settings because the solve's bits depend on them: With MKL, the inverse correlation matrix on one thread differs from the one on two threads by up to 2.3e-10 and from the one on four by up to 2.8e-10, and the eigenvalues differ too. The cluster interface's `IPCluster_set_inv_cov` inverts the same way but is not on DC1's paths, and is unchanged.

**Times** (warm setup, one thread, the code before and after alternated, two processes each; indicative, the machine shared with other jobs): real space 3.00 and 2.64 s before, 1.22 and 1.15 s after; [`fourier_project.py`](../../tests/fourier_project.py) 1.63 and 1.84 s before, 0.96 and 0.93 s after.

**Checks.** `tests/test_npyio.py` (on the branch `legacy`) has a new part, on DC1's real-space covariance in a fresh tables folder: The kept inverse is equal bit for bit to the one computed from the same masked covariance; the first setup on the NPY path solves and writes the copy, the second loads it without solving; the masked and squeezed covariance and inverse are the same bit for bit on the text path and on both; a changed mask and a changed covariance each miss; a copy cut short, one with an altered byte, and a missing one are each computed again and rewritten, with the same matrices. All equal, together with the earlier parts. The 36 vectors of Nov 18 (real space, `fourier_dv.py`, and [`fourier_project.py`](../../tests/fourier_project.py); `"3ab49b0"` and `"dc1"`; two parameter points; 3 rounds each) on the text path, on the NPY path with an empty tables folder, and again with the folder filled are all identical to the vectors before Nov 18's step, and the 24 χ² values of the real-space and [`fourier_project.py`](../../tests/fourier_project.py) vectors (from the interface's `compute_chi2`) are identical on the three paths.

## Dec 16, 2026: the covariance with the data vector's HOD (a prototype)

The covariance layer builds its galaxies from linear biases: Its windows are a bias times n(z), against the matter power. A data vector with the HOD galaxy spectra (`tracers.include_HOD_GX: 1`) therefore had a covariance whose galaxies were not its own. The choice `galaxies` of `covariance_from_model` (`"bias"` by default; `"model"` follows the data vector's HOD where it has one; `"hod"` requires one) gives the covariance the HOD in two steps:

- **The Gaussian part:** Its lens-lens and lens-source spectra are the covariance's own times the ratio of the model's HOD Limber spectra (`C_gg_tomo_limber`, `C_gs_tomo_limber`) to the covariance's Limber spectra, taken at 128 multipoles from the model's table's lowest (20) up and interpolated in ln ℓ, so that the covariance's own non-Limber part, where it has one, keeps its shape. The model has no cross-bin clustering, so a cross-bin spectrum takes the root of the two bins' ratios.
- **The super-sample and connected parts:** Each lens bin's linear bias is the HOD's large-scale bias, `bgal` at the bin's mean redshift (`cosmolike/halo.c`), for the computation (the model's biases are restored after it). Their trispectrum and response stay those of matter times that bias; the HOD's one-halo galaxy terms in them are the next step.

[`tests/cov_hod.py`](../../tests/cov_hod.py), on DC1's real-space configuration with the HOD of [`tests/params/hod_gx.json`](../../tests/params/hod_gx.json) (the Coupon et al. (2012) fits that CosmoLike's `set_HOD` holds) at low accuracy:

- Without an HOD, `"model"` gives the linear-bias covariance bit for bit.
- With it, the Gaussian part's lens spectra equal the HOD's at the nodes within 2.2e-16.
- At ℓ = 20 the HOD's large-scale biases (1.96 to 5.56 across the bins) reproduce the HOD auto spectra within 1.2–2.4%, and within 13% in the highest bin, where the one-halo term already counts.

Against the covariance with the model's linear biases, the HOD raises the diagonal of w by a median factor of 4.8 (3.5 to 8.9) and that of γt by 2.3 (1.7 to 4.3); the super-sample part of w grows by a median of 19 (up to 99), since it carries the bias to the fourth power. ξ± are unchanged. The fits are those of brighter galaxies than DC1's linear biases describe, so the size of the change says more about this HOD than about Roman's.

## Dec 16, 2026: mocks from measured spectra

`pycosmolike.mocks.MockGenerator` draws mock data vectors from a covariance's parts (`Covariance.compute` returns the fields' spectra, the noise, and the operators for it):

- At each multipole ℓ ≤ 300 the measured spectra of all fields are the sample covariance of f_sky (2ℓ + 1) Gaussian modes, drawn by the Bartlett decomposition (exact for any real number of modes at least the number of fields, 24 for DC1, the lens bins and the sources' E and B modes) or as explicit weighted modes below it; they are measured with the covariance's own operators.
- The rest of the Gaussian part, the Gaussian part less the closed-form covariance of the low multipoles, is drawn as a Gaussian (at DC1's point it is positive definite, so nothing is clipped).
- The super-sample mode is `ssc_shell @ g`, as in `pycosmolike.realizations`.

The mocks' covariance is thus the Gaussian and super-sample parts, while the multipoles with few modes keep the skewness of measured spectra.

[`tests/mocks.py`](../../tests/mocks.py), 2,000 mocks at DC1's point at low accuracy (14 s for 2,000; the generator 4.6 s):

- The low multipoles' part matches its closed form, the variance ratios within 0.91 to 1.11.
- The mocks match the Gaussian part, the medians by probe 0.996 to 1.017, and the super-sample mode carries 1.027 of the `ssc` part's trace (z = 0.86).
- The entries are skewed where the low multipoles dominate: ξ₊ has a median skewness of 0.12 and a largest of 0.50, w a largest of 0.41, where a Gaussian's sampling error is 0.055.
- The χ² under the Gaussian part keeps a skewness of 0.048, against the χ² distribution's 0.064.

At Roman's area, then, the non-Gaussianity of the measured spectra shows in single entries at large scales, not in the χ² of the whole vector.

The first version drew every multipole as measured spectra. At the covariance's highest multipole at low accuracy, 4,096, that misses the shape noise at small angles, which the Gaussian part counts from the pairs (ξ₋ down to 2% of its variance). Hence the Gaussian remainder.

## Dec 16, 2026: one model for the data vector and the covariance, and the covariance at any point

**One model.** `covariance_from_model` ([`pycosmolike/forecast.py`](../../pycosmolike/forecast.py)) builds the covariance on the data vector's own model: Its windows read the model's n(z) with its photo-z shifts, its linear biases, its NLA alignments (amplitude and redshift slope, in the Gaussian part; the C's super-sample and connected parts have no alignments), its shear calibration (each source bin's spectra scaled by 1 + m, as the data vector's), its non-Limber Gaussian part where the data vector is non-Limber, RSD in the Gaussian part's clustering where the data vector has it (the Limber RSD window on the lens pairs, and below the non-Limber cutoff the exact Kaiser term, as the data vector's FKEM pair has them; the core's survey covariance refuses RSD with non-Limber, and its cluster forecast's Kaiser input is reused here), and the power spectra the data vector is given (`tables="model"`, refined as the forecast refines its own). Each choice is a setting (`choices`: `ia`, `nonlimber`, `rsd`, `shear_calibration`, `tables`, and `neutrinos`, below), and `model_differences` lists, for every aspect, whether the covariance follows the data vector, differs from it (with what each computes), or is refused; with `strict=True` any difference raises. With every choice set as the forecast has it (no alignments, the forecast's own Gaussian model, no calibration, its own CAMB run, and the photo-z shifts and calibrations at zero), the covariance is the forecast's bit for bit, at low and at full accuracy. What still differs at DC1's point: the alignments, non-Limber, and RSD in the super-sample and connected parts.

The effect of each choice at DC1's maximum-likelihood point (massless neutrinos, as the forecast requires; full accuracy; each case against the covariance that follows the data vector in every choice above), with, for residuals drawn from that covariance, the mean and spread of the change of χ² and the Kullback–Leibler divergence, on DC1's mask (1950 rows):

| Case | Largest change of the total, in units of sqrt(C_ii C_jj) | Mean Δχ² | Spread of Δχ² | KL divergence |
|---|---|---|---|---|
| The forecast's covariance | 0.485 | 20.97 | 5.54 | 3.46 |
| No alignments in the Gaussian part | 0.511 | 14.36 | 5.18 | 3.10 |
| No RSD | 0.156 | 7.05 | 1.41 | 0.213 |
| Limber Gaussian part | 0.176 | 6.94 | 1.85 | 0.341 |
| No shear calibration | 0.030 | 0.301 | 0.504 | 0.032 |
| The forecast's own CAMB run | 0.002 | 0.103 | 0.044 | 0.0002 |
| Photo-z shifts at zero | 0.027 | −0.559 | 1.13 | 0.158 |

So most of the difference between the forecast's covariance and the data vector's model is the alignments in the Gaussian part: NLA at DC1's point (A1 = 0.60, η = −1.53) changes the shear diagonal by up to 51%. RSD comes next, in clustering alone (its diagonal by up to 16%, a χ² by 7.1 on average, with a spread of 1.4). With RSD, the non-Limber Gaussian part matters more than without it (before RSD entered the covariance, Limber against non-Limber moved a χ² by 0.41 on average, with a spread of 0.64; with it, by 6.9 and 1.8), since the Limber RSD window departs most from the exact Kaiser term at the low multipoles that non-Limber covers. The shear calibration and the photo-z shifts each move a χ² by a fraction of its spread; the power spectra's source, by a tenth of one. (At low accuracy the effects are the same to two digits: [`dev/cov_model.py`](../../dev/cov_model.py) on both.)

The covariance's own model signal (the spectra its parts are built from, projected as the data vector is) against the data vector ([`tests/cov_rsd.py`](../../tests/cov_rsd.py), the largest difference in units of an error bar): at full accuracy 0.002 in ξ±, 0.022 in γt, and in w 0.056 with RSD in both and 0.215 with it in neither, while RSD itself moves w by up to 1.14 error bars in the data vector and 1.09 in the covariance's signal; at low accuracy, much larger (6 in ξ+, 42 in ξ−, 14 in γt, 8 in w), from the coarse settings' spectra, which the low-accuracy covariance is for only as a quick check.

**Massive neutrinos** (`choices={"neutrinos": "cb"}`; the core refuses them, its halo model holding the cold matter's moments without a mapping to total matter, `cosmolike/covariances/halo_cov.c`): the super-sample and connected parts from the cold matter's halo model, every linear power it reads the cold matter's (the tables' P_cb), the neutrinos smooth on the shells' scales, so that the matter trispectrum is f_cb⁴ T_cb and the response transfers the cold halo model's fractional response to the total nonlinear P; the long mode's power stays the total matter's, and the Gaussian part's non-Limber spectra are the separable total-matter ones, as the data vector's are. [`tests/cov_neutrinos.py`](../../tests/cov_neutrinos.py) (low accuracy): with massless neutrinos the option changes nothing, bit for bit (it then reads the total power, which equals the cold one but for CAMB's rounding, 4e-14); at mnu = 0.06 eV it computes a positive definite total. Against mnu = 0 at the same Ωm and A_s, the diagonal moves by up to 8% in the Gaussian part, 12% in the super-sample part, and the total's by 11%, a χ² by 45 on average (spread 2.2): the cosmology's own change (the power's suppression by free-streaming), not the treatment's, which no comparison here separates; an approximation the C does not make, listed by `model_differences`.

**At any point.** `covariance_at(cov, params)` moves a covariance to another point: the model updated there (its n(z), shifts, biases, alignments, calibration), the cosmology and the tables recomputed, and the footprint, the real-space operators, and their compression kept, keyed on the settings they depend on. [`tests/cov_point.py`](../../tests/cov_point.py) (low accuracy) moves the first source bin's photo-z shift by 0.05: The moved covariance is equal bit for bit to one built afresh at that point, the return is equal to the first, the shift changes every part (the Gaussian by up to 0.32 of the largest entry, the total by 0.45) and leaves the clustering of lens bins 2 to 8 unchanged, and the kept stage takes 0.0000 s instead of 0.14 s (each covariance about 21 s on one thread).

**The matter tables kept** (Dec 16, 2026). The halo moments, the connected trispectrum, and the super-sample response depend on the cosmology, the radial shells, the operators, and the settings that compute them, not on the tracers, so `covariance_at` keeps them while those stay (a point moved in its nuisance parameters alone), keyed on the cosmology's cache key, the accuracy table's values, and every setting they read. [`tests/cov_point.py`](../../tests/cov_point.py) checks that the moved covariance keeps them (their stages take no time), that a fresh one computes them, and, as before, that the moved covariance equals the fresh one bit for bit. At low accuracy a move takes 11.5 s against 18.4 s; at full accuracy on one thread, 144.7 s against 265.3 s (the trispectrum's 91 s, the halo moments' 12 s, and the response's 9 s kept). A move in a cosmological parameter changes the key and computes them again.

**The sums on nodes** (Dec 17, 2026, an option). With the setting `gaussian_nodes` (real space), the spectra are computed at nodes only and the Gaussian part's and the mean signals' sums over multipoles read them through cubic Lagrange weights ([`docs/speed.md`](../speed.md)). [`tests/cov_nodes.py`](../../tests/cov_nodes.py): with every multipole a node, every part equals the exact sums' within 4.2e-15 of sqrt(C_ii C_jj); with the default nodes, at low accuracy, within 2.0e-7 (the super-sample part 4.6e-9), the χ² of 1,000 draws moved by at most 1.8e-5; at full accuracy, 2.7e-7 and 2.0e-5. In a likelihood whose covariance follows the point (`VaryingCovarianceLikelihood.from_model` with `gaussian_nodes`, or the Cobaya adapter's `covariance_nodes: true`; the default stays the exact sums), along five points a chain might visit (DC1's maximum-likelihood point, then Ωm + 0.02, A_s + 0.1 × 10⁻⁹, the first source bin's photo-z shift + 0.02, and the first lens bin's b1 + 0.1, each from the one before; [`dev/varying_nodes.py`](../../dev/varying_nodes.py), full accuracy, four threads): A point takes 69 to 73 s against 110 to 116 s with the exact sums, a χ² of 258 to 9,124 moves by 2.2e-4 at most, and ln det C by 3.6e-6 (Dec 17, 2026).

**At moved points.** [`tests/cov_points.py`](../../tests/cov_points.py) computes the covariance at 14 points, each DC1's maximum-likelihood point with one parameter moved (Ωm + 0.02, Ωb + 0.005, H0 + 2, n_s + 0.02, A_s + 0.1 × 10⁻⁹, the first lens bin's b1 + 0.1, the first source bin's photo-z shift + 0.02, and NLA in the Gaussian part with A1 = 0.5, by the forecast's way; by the model's way the ML point, the photo-z shift + 0.02, the shear calibration + 0.05, A1 + 0.3, and η + 0.5), frozen at low accuracy as the SHA-256 of each part. The core's forecast at the nine forecast points (the branch `legacy`, its `tests/cov_points.py`), on the default build and on two others (without fused multiply-adds, and unoptimized), against pycosmolike at low accuracy, as the largest relative change of a diagonal entry and the largest change in units of sqrt(C_ii C_jj):

| Point | Part | pycosmolike against the default build | The other builds against it (the larger) |
|---|---|---|---|
| ML, b1, photo-z, NLA | Gaussian | 8.6e-15 / 7.8e-15 | 3.0e-13 / 3.1e-13 |
| | super-sample | 1.6e-6 / 2.1e-7 | 6.3e-7 / 1.7e-7 |
| | connected | 6.5e-6 / 4.4e-7 | 9.3e-8 / 7.5e-9 |
| | total | 3.8e-7 / 3.8e-7 | 1.7e-7 / 1.7e-7 |
| Ωm, Ωb, H0, n_s, A_s | total, the largest of the five | 1.9e-8 / 2.4e-8 | 8.7e-8 / 1.3e-7 |

At the five cosmology points, pycosmolike's total is within the builds' spread or at its edge (at most 1.2 times it, at n_s + 0.02 and Ωm + 0.02); at the four points of DC1's cosmology it is about twice the spread, from the connected part's diagonal, as on DC1's low-accuracy covariance before (The covariance, above: at the coarse setting, up to about three times the spread). The nuisance moves (b1, the photo-z shift) change every part (each point's hashes differ from the ML point's) but leave pycosmolike's distance from the C the same to the digits shown, which places it in the halo-model integrals at DC1's cosmology, the same at these points; NLA changes the Gaussian part alone, the C's non-Gaussian parts having no alignments.

**The reference's band.** The core's covariance at full accuracy at DC1's point, at the configuration's accuracy boost 1 and 2 (the Roman project's `configuration(accuracy_boost=2)`, its survey kept), against boost 1, beside pycosmolike's against it:

| Against the core at boost 1 | Part | Diagonal | Whole | Mean Δχ² | Spread | KL |
|---|---|---|---|---|---|---|
| The core at boost 2 | Gaussian | 1.0e-4 | 1.0e-4 | | | |
| | super-sample | 0.057 | 2.6e-3 | | | |
| | connected | 0.43 | 1.4e-3 | | | |
| | total | 3.9e-3 | 3.9e-3 | −0.036 | 0.079 | 7.8e-4 |
| pycosmolike | Gaussian | 1.2e-14 | 1.2e-14 | | | |
| | super-sample | 1.5e-5 | 1.6e-6 | | | |
| | connected | 8.0e-4 | 6.6e-6 | | | |
| | total | 6.0e-6 | 6.0e-6 | −1.0e-5 | 1.6e-5 | 1.8e-11 |

The core's own accuracy moves its covariance by 0.4% of an error bar's square and a χ² by about 0.08 (spread), the connected part's diagonal by up to 43% where it is small; pycosmolike's distance from the core is 650 times below that on the total, and 5,000 times on the spread of Δχ².

## Dec 17, 2026: the HOD's one-halo galaxy terms in the connected part (an option)

With `galaxies` set to "hod" the connected part's galaxy rows took the matter trispectrum times the HOD's large-scale biases (above). The choice `hod_connected` of `covariance_from_model` (`"bias"` by default, that approximation; `"one_halo"`, with `galaxies` "hod" only) adds the HOD's own one-halo term ([`pycosmolike/covariance/hod_trispectrum.py`](../../pycosmolike/covariance/hod_trispectrum.py)): For each pair of rows, the one-halo trispectrum with each galaxy leg weighted by the HOD's occupation (centrals and Poisson satellites independent of the central, as in `p_gm` and `p_gg`, a halo's central counted once across two galaxy legs of one lens bin), less the bias approximation's one-halo part (the matter term times the biases), on the C covariance's own mass nodes, abundance, and profiles, so that the term removed is the covariance's own I04 and the two-halo and super-sample terms stay as they were. The occupation is cut to the HOD's own density integral's range (`hod_tables`: 10^(lg M_min − 2) to the halo model's largest mass), below which `HOD_ns`'s floor of 1e-15 would weigh the abundant small halos. The HOD has no cross-bin clustering, so the term has no cross-bin clustering rows. It needs massless neutrinos, as the connected part does.

[`tests/cov_hod.py`](../../tests/cov_hod.py), part 4, at low accuracy (the correction takes 71 s on one thread): the Gaussian and super-sample parts unchanged bit for bit; the connected part the approximation's plus the correction; the matter term removed equal to the C's I04 on the same nodes within 2.7e-15 at three shells and, through the correction itself with an occupation for which the HOD's own term vanishes, to minus the connected part's one-halo term within 7.8e-16 of the largest; the HOD's densities on those nodes 0.993 to 1.000 of `ngal`. At full accuracy (`hod_pd.py` of the working files), against the approximation:

| Diagonal, one-halo against the approximation | γt | w | ξ± |
|---|---|---|---|
| Connected part, range (median) | 0.55 to 2.53 (1.000) | 0.59 to 1.35 (1.000) | 1 |
| Total, range (median) | 0.90 to 1.13 (1.000) | 0.81 to 1.05 (1.000) | 1 |

The term matters at small angles, where the connected part is large: The total's diagonal moves by up to 13% in γt and 19% in w.

**Not positive definite with the HOD's spectra.** Each probe's block of the covariance with the HOD is positive definite, the whole matrix is not, with either connected part and at either accuracy: The smallest eigenvalue of the correlation matrix is −1.98 for the Gaussian part alone, −0.82 for the total with the approximation, and −1.23 with the one-halo term (full accuracy). The cause is in the Gaussian part's field matrix, S(ℓ) + N (the signal of every lens and source field and the survey's noise), whose positivity a Gaussian covariance needs at every multipole: With the linear biases it is positive at all 4,095 multipoles; with the HOD's spectra, it has a negative eigenvalue at 4,094 of them (the smallest, −0.78 of the correlation, at ℓ = 1,733, mostly the first two lens bins and the last two source bins). Each lens-source pair alone satisfies Cauchy–Schwarz (C_gs² at most 0.56 of (C_gg + N)(C_ss + N)) and the lens block alone is positive, but the HOD's C_gs grows with ℓ much faster than the root of its C_gg: For the first lens bin, against the linear biases', C_gs is 1.9 times larger at ℓ = 100 and 5.3 times at ℓ = 1,733, while the root of C_gg is 1.7 and 2.2 times larger. So the galaxy-matter correlation the HOD's spectra imply exceeds one, seen through several nearly degenerate source bins. In the halo model, P_gm² ≤ (P_gg + 1/n̄) P_mm holds with the HOD's own n̄, and the survey's noise is far smaller than the HOD's: The projected Poisson noise of the HOD's galaxies (∫ dz n_i(z)² H(z) / (χ² n̄_i^HOD), from `ngal`) is 190 to 340 times DC1's lens noise in the first two bins and 21 to 67 times in the others (this HOD, Coupon et al. (2012), describes galaxies 21 to 340 times rarer than DC1's lenses). With the HOD's own noise on the lens fields in place of the survey's, the field matrix is positive at all 4,095 multipoles (the smallest eigenvalue of the correlation, 0.012). So the covariance with the HOD is positive definite only with an HOD that matches the survey's density, and the indefinite matrix measures how far this HOD is from DC1's lenses, not a fault of the covariance. Both remedies are below.

## Dec 17, 2026: the HOD's own lens noise, and an HOD fitted to DC1's lens densities

Two ways to make the HOD's covariance consistent with the HOD's own density, both positive definite at full accuracy.

- **The lens noise from the HOD's own density** (the choice `lens_noise` of `covariance_from_model`: `"survey"` by default; `"hod"`, with `galaxies` "hod" only). Each lens bin's shot noise is N_i = ∫ dz n_i(z)² H(z)/(χ² n̄_i^HOD(z)) (`Covariance._hod_lens_noise`, from `ngal` on 4,000 redshifts over the lens n(z)), which is 1/n for an HOD whose density follows the bin's n(z) with n galaxies per steradian. With the HOD of [`tests/params/hod_gx.json`](../../tests/params/hod_gx.json), it is 21 to 342 times the survey's.
- **An HOD fitted to DC1's lens densities** ([`dev/hod_fit.py`](../../dev/hod_fit.py), the result [`tests/params/hod_dc1_density.json`](../../tests/params/hod_dc1_density.json)). Each bin's log M_min, log M_1, and log M_0 move by one shift, the HOD's shape kept, until its own noise equals the survey's 1/n (41.3/8 galaxies per arcmin² per bin), by secant steps (4 steps to 1e-4 in ln N). The shifts are −2.43 dex in the first bin to −0.98 in the last. The fitted HOD's large-scale biases at the bins' mean redshifts, 1.31, 1.48, 1.51, 1.83, 1.85, 2.02, 2.36, and 3.32, come within 11% of DC1's linear biases (1.18 to 3.44), which they were not fitted to.

[`dev/hod_covariance.py`](../../dev/hod_covariance.py) at full accuracy, at DC1's maximum-likelihood point with massless neutrinos: the smallest eigenvalue of the correlation matrix (the linear biases' covariance, for reference, 5.0e-4):

| HOD and lens noise | Gaussian part | Total, connected part with the large-scale biases | Total, with the HOD's one-halo term |
|---|---|---|---|
| `hod_gx.json`, the HOD's own noise | 1.16e-3 | 1.16e-3 | 1.16e-3 |
| Fitted to DC1's densities, the survey's noise | 7.5e-4 | 7.4e-4 | 1.7e-4 |

Against the linear biases' covariance, the diagonal's median in γt and w is 4.1 and 6.2 times larger with `hod_gx.json` and its noise, and 1.21 and 0.95 times with the fitted HOD. With the fitted HOD, the one-halo term raises w's diagonal by up to 16 times at the smallest angles, the denser HOD's small halos sharing galaxies. [`tests/cov_hod.py`](../../tests/cov_hod.py), part 5, checks the noise option at low accuracy.

**The one-halo term made faster** (Dec 17, 2026), once both remedies were positive definite: at full accuracy, on one thread, 99 s before and 26 s after (22 s on 8 threads), the same correction within 4e-16 of its largest entry (1.3e-15 of √(C_ii C_jj) in the connected part). Three changes in `one_halo_correction`: the occupation and the factor n b, which depend on the mass alone, are applied after the angular projection rather than before it, so each lensed combination projects one array per shell instead of building it at every multipole; the matter-only rows are projected once per probe, not per combination; and the shells' matrices are summed into the rows with one product over the shells per pair of combinations (`expand_rows`), not a matrix-sized update per shell. [`tests/cov_hod.py`](../../tests/cov_hod.py) passes unchanged.

## Dec 17, 2026: the Gaussian part on the data vector's spectra (an option)

The covariance layer computes its own spectra (its own Limber integrals, non-Limber part, and RSD, on its own grids); the second half of the consistency between the data vector and its covariance. The choice `spectra` of `covariance_from_model` (`"own"` by default, the layer's; `"model"`: the Gaussian part on the data vector's own spectra, as its Legendre sums read them, for every pair the vector computes, below its largest multipole, the other entries the layer's own; refused with `galaxies` "hod") measures what the layer's own spectra cost. [`tests/cov_spectra.py`](../../tests/cov_spectra.py) at DC1's maximum-likelihood point (massless neutrinos), at full accuracy (`COV_FULL=1`, 125 s against 124 s):

- The super-sample and connected parts unchanged, bit for bit; the Gaussian part changed.
- The spectra replaced against the layer's own (the largest difference, in units of each pair's largest): shear 1.2e-3 (1.5e-3 relative, at ℓ = 2), clustering 3.2e-3 (6.2e-3 relative, bin 8 at ℓ = 6), galaxy-galaxy lensing 0.20 (37% relative, at the pair of lens 6 and source 5 at ℓ = 70, where the pair's signal is small).
- The covariance's signal against the data vector, in error bars, with the layer's spectra and with the vector's: ξ+ 2.3e-3 and 2.5e-4, ξ− 2.7e-3 and 2.2e-4, γt 0.022 and 4.8e-4, w 0.056 and 0.026. What is left is the projection (the layer's bin-averaged operators against the vector's Legendre sums), largest in w.
- The effect: the total changes by 2.5e-3 of sqrt(C_ii C_jj) at most; for residuals drawn from the default, Δχ² 0.56 on average with a spread of 0.13, and a Kullback–Leibler divergence of 0.0019, on DC1's mask (1950 rows).

So the layer's own spectra are an approximation at the level of 0.6 in a χ², smaller than RSD's or the alignments' (the table of the section before), and the default stays the layer's own, as the C's. The survey, the model, and an implementation of one covariance from one set of spectra are the next steps of that consistency.

## Dec 17, 2026: the super-sample part beyond the long mode's Limber approximation, with the tidal term

CosmoLike's super-sample part takes the long mode in Limber: σ_b² = Σ_L (2L + 1) C^W_L P_lin((L + ½)/f_K)/(Ω² f_K²), at each shell alone (`cosmolike/covariances/ssc_cov.c`). The site's test 2 for that file asks whether the curved-sky kernel of Barreira, Krause & Schmidt (2018), with and without its tidal term, changes the parameter errors by more than 5%. [`dev/ssc_beyond_limber.py`](../../dev/ssc_beyond_limber.py) computes it on the package's own super-sample part:

- **The kernel.** The super-sample part is A K Aᵀ, A the shells' responses, and K the long mode's kernel in distance: in Limber, diagonal; exactly, (2/π) Σ_L (2L + 1) C^W_L/Ω² ∫ dk k² F(k, χ) F(k, χ'), with F = P_lin(k, χ)^½ [j_L(kχ) + (j_L/6 + j_L''/2) R_K/R] for the tidal term (R_K P = (8/7 − d ln P/d ln k) P, the matter legs only; a galaxy leg's tidal response is its linear bias times the matter's, with no tidal bias and no count term). The exact kernel is computed below L = 50 on a grid even in ln χ (4,000 points; the shells' factors interpolated), and its difference from the Limber kernel on the same grid is added to the package's term; above L = 50, the Limber kernel is kept (where the exact over Limber is 0.990 and falling toward 1, and less than 1% of the Limber term lies), without the tidal term, which the run with it therefore holds below L = 50 alone.
- **Its checks.** The Limber kernel rebuilt from the shells reproduces the package's super-sample part within 5.2e-14; on the fine grid, the shells' within 1.3e-4 of the largest entry. At low accuracy, 4,000 points in place of 2,000 change a multipole's ratio by 1e-3 at most, and the k range doubled by 6e-4. A grid even in the shells' distances aliased above L ≈ 20 (the ratio rose to 1.008 at L = 47 whatever the k step), which the grid in ln χ removed.
- **Per multipole,** exact over Limber (the diagonal's sum): 3.91 at L = 0, 1.74 at L = 1, 1.21 at L = 3, 1.03 at L = 9, 0.993 at L = 21, 0.988 at L = 33, 0.990 at L = 47. The survey's window holds 99% of the Limber term below L = 42.
- **Two footprints:** the package's default, a spherical cap of DC1's 2,415 square degrees, and, as the test asks, a Roman footprint: the planning map of the High Latitude Wide Area Survey's medium tier in F158 that [`dev/roman_footprint.py`](../../dev/roman_footprint.py) reads (2,869 square degrees, N_side 4096; `capture --footprint`). Each multipole's ratio above is the same for both, since a multipole's window power cancels in it; the footprints differ in how they weight the multipoles.
- **The diagonal** at full accuracy (DC1's maximum-likelihood point), on the Roman footprint (on the cap in parentheses): the super-sample part, exact over Limber at the median, ξ+ 1.03 (1.03), ξ− 1.04 (1.04), γt 1.69 (1.88), w 1.60 (1.79); with the tidal term, 1.27 (1.25), 1.28 (1.27), 1.45 (1.48), 1.65 (1.84). The total changes by at most 1.2% (1.3%) in ξ+, 1.1% (1.2%) in ξ−, 11.5% (14%) in γt, and 5.5% (6.3%) in w; with the tidal term, 8.5% (8.4%), 7.5% (7.3%), 28.5% (26%), and 12.8% (12%).

The parameter errors, Fisher forecasts with the derivatives of Dec 16, 2026 ([`dev/fisher_covariances.py`](../../dev/fisher_covariances.py); with the bias steps of `forecast_steps`, every ratio below is the same within 1e-4), with every parameter free or with the challenge's priors on the sources' Δz and m, each error with the exact form over the error with the package's (the largest change among all parameters in the last column), on the Roman footprint (on the cap in parentheses):

| Probes | Priors | Super-sample part | σ8 | Ω_m | Largest change |
|---|---|---|---|---|---|
| 3x2pt | none | beyond Limber | 1.0022 (1.0023) | 1.0060 (1.0068) | 1.0081 (1.0090), Δz of source bin 2 |
| 3x2pt | none | with the tidal term | 1.0086 (1.0082) | 1.0121 (1.0116) | 1.0364 (1.0340), Δz of source bin 1 |
| 3x2pt | Δz and m | beyond Limber | 1.0046 (1.0056) | 1.0056 (1.0068) | 1.0146 (1.0172), b of lens bin 2 |
| 3x2pt | Δz and m | with the tidal term | 1.0088 (1.0095) | 1.0319 (1.0310) | 1.0319 (1.0310), Ω_m |
| Cosmic shear | none | beyond Limber | 1.0027 (1.0028) | 1.0026 (1.0026) | 1.0037 (1.0037), Δz of source bin 2 |
| Cosmic shear | none | with the tidal term | 1.0013 (1.0010) | 1.0024 (1.0021) | 1.0043 (1.0040), m of source bin 1 |
| Cosmic shear | Δz and m | beyond Limber | 1.0012 (1.0015) | 1.0022 (1.0027) | 1.0033 (1.0036), IA's η |
| Cosmic shear | Δz and m | with the tidal term | 1.0080 (1.0086) | 1.0211 (1.0211) | 1.0211 (1.0211), Ω_m |

So for Roman's DC1, the Limber kernel changes no parameter error by more than 3.6% on the Roman footprint (3.4% on the cap), under the test's 5%, with or without the tidal term, and stays the package's, as the C's. The diagonal of γt and w changes by more (up to 28.5% with the tidal term) than the errors do. The map's power above L = 4 N_side (16,384) is not reliable, which does not matter here: 99% of the Limber term lies below L = 50. Not included: a tidal bias of the galaxies and the count term's tidal part, both absent from CosmoLike's response too. Run, from the repository's top folder with the inputs' folder in `PYCOSMOLIKE_DATA` ([`tests/README.md`](../../tests/README.md)), and for `--footprint`, healpy, healsparse, and the map from STScI's notebooks (`spacetelescope/roman_notebooks`, `notebooks/footprint_visualization/aux_data/`): `python dev/ssc_beyond_limber.py capture tests/params/dc1_real_ml.json <capture> --full [--footprint <map.hsp>]`, then `kernel <capture> <kernel> --lsplit 50 --nfine 4000 --kreach 8 --processes 12` (about 13 minutes on 12 processes), then `fisher <capture> <kernel> <derivs.npz> <out.json>`, with the derivatives of `python dev/fisher_covariances.py derivs <derivs.npz>`.
