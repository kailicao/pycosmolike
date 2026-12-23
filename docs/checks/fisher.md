# Fisher forecasts

## The current result

[`pycosmolike/fisher.py`](../../pycosmolike/fisher.py) gives the Fisher paper's Table 1 (Cao et al. 2026, [arXiv:2601.00438](https://arxiv.org/abs/2601.00438)) as today's C computes it: The 154 figures of merit and signal-to-noise values of DC1's real-space forecast (Table 1 and its Gaussian-only, prior, fixed-parameter, and biases-only companions) agree with CoCoA's core of Nov 4, 2026, at the same derivative steps, to 1.2e-4 relative at most and 1.4e-7 in the median ([`tests/fisher_table1.py`](../../tests/fisher_table1.py), Dec 16, 2026). With the data vector's own covariance model, and with the covariance's trace term, the figures of merit move by a few percent (Dec 16, 2026, below).

## Dec 22, 2026: the χ² to second order

`dali_chi2` takes the data vector to second order in the parameters (the doublet of Sellentin, Quartin & Amendola 2014, [arXiv:1401.6892](https://arxiv.org/abs/1401.6892)), where the Fisher matrix takes it to first. [`dev/dali_check.py`](../../dev/dali_check.py) compares both with the model's own χ² in Ω_m and A_s, the other parameters fixed, along the two axes of their Fisher ellipse (DC1's real-space vector and mask, at the challenge's assumed truth, `tests/params/dc1_real_assumed_truth.json`; the covariance of the vector's own model there, at full accuracy with the choice `neutrinos: "cb"`, fixed):

| Axis | Offset (errors) | Model | Fisher | Second order |
|---|---|---|---|---|
| long | −8 | 61.28 | 64.00 | 61.74 |
| long | −4 | 15.510 | 16.000 | 15.543 |
| long | +4 | 16.796 | 16.000 | 16.808 |
| long | +8 | 71.50 | 64.00 | 71.87 |
| short | −8 | 64.626 | 64.000 | 64.625 |
| short | +8 | 63.374 | 64.000 | 63.381 |

Second order brings the χ² at four errors from within 5% to within 0.3%, and at eight from within 11% to within 0.8%. Half the steps of the second derivatives move it by at most 0.07 at eight errors. The covariance is fixed: The trace term's counterpart, for a covariance that follows the parameters, is not in the function. On vectors quadratic in their parameters, [`tests/fisher_unit.py`](../../tests/fisher_unit.py) finds the function exact.

## Dec 22, 2026: the posterior beyond the Fisher matrix, and its intervals' coverage

[`dev/posterior_check.py`](../../dev/posterior_check.py) computes DC1's posterior in 31 parameters, with the challenge's priors on the photo-z shifts and the calibrations. The data are the model's own vector at the challenge's assumed truth, and the covariance is the vector's own model there, fixed. Each error over the Fisher matrix's, from Cobaya's chains, from samples of the second-order posterior weighted by the model's own χ², and from the second order alone (`dali_samples`):

| Parameter | Real: chains | weighted | second order | Fourier: chains | weighted | second order |
|---|---|---|---|---|---|---|
| Ω_m | 1.039 | 1.026 | 0.999 | 0.980 | 0.987 | 1.002 |
| A_s | 0.757 | 0.799 | 0.732 | 1.056 | 1.001 | 0.972 |
| n_s | 0.860 | 0.861 | 0.812 | 1.089 | 1.020 | 1.007 |
| H0 | 0.714 | 0.770 | 0.700 | 1.036 | 0.976 | 0.933 |
| Ω_b | 0.712 | 0.774 | 0.715 | 0.963 | 0.937 | 0.897 |
| A_1 (alignments) | 1.007 | 0.993 | 0.991 | 1.008 | 0.992 | 0.998 |
| b_1 (first lens bin) | 1.018 | 0.991 | 0.982 | 0.974 | 0.988 | 0.985 |

- **In real space, the Fisher matrix overstates the errors** of H0, Ω_b, and A_s, by 1.25 to 1.4 times, along the direction in which the three are nearly degenerate. The other parameters' hold better, and Fourier space's within about 10%.
- **Second order repairs most of it:** At the chains' samples, the rms difference from the true χ² falls from 127 to 1.4 in real space, and from 113 to 0.8 in Fourier space.
- **What the columns rest on.** The weighted samples (6,600 in each space) count as 4,055 independent ones in real space and 5,959 in Fourier space. The chains' largest R − 1 is 0.17 and 0.10, so they are less certain along the longest axes.

[`dev/interval_coverage.py`](../../dev/interval_coverage.py) fits 2,000 noisy vectors with the vector to second order. The fraction whose profile interval (a rise of the χ² by 1) holds the truth, where 0.683 is expected:

| Parameter | Real | Fourier |
|---|---|---|
| Ω_m | 0.700 ± 0.010 | 0.657 ± 0.011 |
| A_s | 0.647 ± 0.011 | 0.693 ± 0.010 |
| n_s | 0.650 ± 0.011 | 0.684 ± 0.010 |
| H0 | 0.641 ± 0.011 | 0.669 ± 0.011 |
| Ω_b | 0.645 ± 0.011 | 0.664 ± 0.011 |
| A_1 (alignments) | 0.694 ± 0.010 | 0.695 ± 0.010 |
| b_1 (first lens bin) | 0.687 ± 0.010 | 0.675 ± 0.010 |

So the intervals hold the truth nearly as often as they claim, a few percent less often for the parameters whose errors the Fisher matrix overstates.

## Dec 22, 2026: the best fit of a noisy vector, and a vector smooth in the parameters

**The data vector jumps a little as the parameters move.** Along each of the two longest axes of DC1's real-space posterior (the principal components of the inverse Fisher matrix, one standard deviation to each side in 33 steps), the vector departs from a smooth curve, a polynomial of ninth order in the offset. In √Δχ², under a covariance of the challenge's survey, by at most:

| Axis | Default | CAMB's ln P smoothed along the axis | Both settings below |
|---|---|---|---|
| Ω_m and the biases | 0.021 | 0.021 | 0.0006 |
| H0, Ω_b, and A_s | 0.036 | 0.036 | 0.006 |

So the difference of two χ² of noisy data carries an error of several hundredths, and CAMB's power is not the cause. Two features of the core's algorithm are:

- **A source bin's n(z) that the table cuts off.** DC1's highest source bin still has 8% of its peak at the table's top, z = 4, so its n(z) ends in a step. The source integrals' far edge moves with the largest positive shift of any bin, and the step moves with its own bin's shift, so the step crosses the integrals' nodes whenever the two differ (up to 0.021, in ξ± and γt). Shifts moved all together leave the vector smooth, and so hide it. `accuracy.source_edge: fixed` does not cure it: The highest bin's shift alone still gives 0.019. A redshift a little below the table's top does (`accuracy.source_edge: 3.99`, three prior widths of a shift), since every bin's step then stays outside the integrals.
- **The switch from the non-Limber sums to Limber** comes at the block of multipoles where the two agree within 1% (γt) or 0.2% (w), and goes from one block to another as the parameters move (0.018 along the first axis's cosmology, in γt). `accuracy.nonlimber_tolerance: 0` keeps the sums up to multipole 150 for every pair, which leaves 0.0006.

Together, at 3.99 and 0, they change DC1's vector by Δχ² = 0.072. The tolerance takes its time from 181 to 197 ms. An edge at 3.98 costs a Δχ² of 0.33, and one at 3.95, 3.6, since the integrals leave out more of the highest bin, so the edge belongs as close to the top as the shifts allow. The defaults stay the core's. [`tests/smooth_vector.py`](../../tests/smooth_vector.py) checks both.

**The fit.** [`dev/fit_ways.py`](../../dev/fit_ways.py) fits one noisy draw of DC1's vector (the challenge's covariance, 31 parameters, its priors) by `best_fit`'s Gauss-Newton steps, and by `coordinate_descent`, one direction at a time, along the parameters and then the principal components of the inverse Fisher matrix.

| Space | Vector | Way | Least χ² | Iterations or sweeps | Vectors computed | Time (one thread) |
|---|---|---|---|---|---|---|
| Fourier | default | `best_fit` | 1525.550 | 7 | 508 | 303 s |
| Fourier | default | `coordinate_descent` | 1525.550 | 7 | 1,292 | 2,382 s |
| Fourier | smooth | `best_fit` | 1525.559 | 7 | 508 | 285 s |
| Fourier | smooth | `coordinate_descent` | 1525.616 | 5 | 917 | 1,691 s |
| Real | default | `best_fit` | 1968.945 | 8, unconverged | 646 | 502 s |
| Real | default | `coordinate_descent` | 1968.979 | 8 | 1,485 | 3,054 s |
| Real | smooth | `best_fit` | 1968.843 | 5 | 254 | 187 s |
| Real | smooth | `coordinate_descent` | 1968.873 | 8 | 1,483 | 3,351 s |

- **`best_fit` is the better default.** With the smooth vector it converges in real space too, in 254 vectors.
- **The coordinate descent stops short along the longest axes,** by 0.03 to 0.06 in χ² in three of the four runs, up to 0.19 of an error (A_s) in real space and 0.34 (H0) in Fourier space. The smooth vector does not change that: Its last sweeps gain less than its tolerance while the point still moves. Its use is a start far from the minimum, or a function whose derivatives are not to be trusted.

## Dec 16, 2026: exact derivatives by dual numbers (a prototype)

The Fisher paper's derivatives needed a step search, and its photo-z derivatives were the most sensitive to the step ([`docs/versions.md`](../versions.md), The source edge). `pycosmolike.autodiff` restates one chain in NumPy on forward-mode dual numbers (`Dual`, an array with one tangent per parameter): the sources' n(z) shifted by dz_j (natural cubic splines of the normalized histograms at the bins' midpoints), their lensing efficiency, and the shear Limber integral, without alignments. One evaluation gives the spectra and their derivatives in all eight shifts. [`tests/autodiff.py`](../../tests/autodiff.py), at DC1's maximum-likelihood point with the alignments at zero:

- **The spectra:** within 7e-4 of the package's `C_ss_tomo_limber` at ℓ = 100 to 3,000 (seven bin pairs; the difference is the restatement's own n(z) spline and integration rule).
- **The derivatives:** equal to the restatement's own central differences within 8.7e-9 of the largest, and to the package's five-point derivatives (step 0.002) within 2.4e-4.
- **The time:** 0.20 s for the spectra at four multipoles with eight derivatives, against 0.04 s per point of the package's spectra, four points per shift in a five-point stencil.

**The lens probes** (Dec 17, 2026). `limber_3x2pt` adds the lenses' windows, b_i n_i(z − Δz_i) dz/dχ, and gives the clustering and galaxy-galaxy lensing spectra with the shear ones, their tangents in the eight source shifts, the eight lens shifts, and the eight linear biases (24 parameters in one evaluation). Against the package with RSD off: the clustering spectra within 1.5e-3 and galaxy-galaxy lensing within 6.2e-4; the bias derivatives equal their closed form (2C/b, C/b) within 1e-12; the derivative in bin 3's shift (lens and source together, as in the challenge) within 1.8e-3 of the package's five-point derivatives. Writing it found a fault in `Dual`: A constant times a dual was given zero tangents broadcast against the dual's value, which happened to work while the parameters numbered the bins; a constant now carries no tangent.

The cosmology enters through the power tables, which CAMB gives without derivatives, so a differentiable pipeline needs either derivatives of the tables (an emulator, or finite differences of the tables alone) or a differentiable Boltzmann code. The package's kernels are compiled by Numba for floats, so neither dual numbers nor complex steps pass through them; carrying the structure here to every kernel means either a second, dual-aware version of each kernel or a port to a framework of automatic differentiation such as JAX.

## Dec 17, 2026: the five-point derivatives' stability over the step

The package's derivatives are numerical (five-point stencils, [`pycosmolike/fisher.py`](../../pycosmolike/fisher.py)). [`dev/step_stability.py`](../../dev/step_stability.py) takes them in the eight photo-z shifts (each lens and source bin together, as the challenge ties them) and the eight linear biases at DC1's maximum-likelihood point (the alignments at zero) over 21 steps from 1e-8 to 0.05, in two ways (the script prints every step):

- **The Limber spectra against the dual numbers** (C_ss of the 36 source pairs, C_gs of the 61 pairs the model includes, C_gg of the 8 lens bins, at ℓ = 30 to 3,000, RSD off; the largest difference in units of the parameter's largest derivative). The biases: 2e-5 to 6e-4 at every step, the restatement's own floor (its spectra are within 0.2% to 0.5% of the package's), with the derivative unchanged from step to step to 1e-11. The shifts: 4e-5 to 4e-4 at steps from 1e-3 to 1e-2, worse at the smallest steps (2.4e-4 to 2e-3 at 1e-7, the spectra's rounding divided by the step), and the eighth bin's 1.3e-2 to 5e-2 at every step, where the restatement's handling of the table's top edge and the package's differ (the dual numbers are no exact reference for that bin; which edge is right is not settled here).
- **The real-space data vector** (DC1's configuration: non-Limber and RSD, where the dual numbers do not reach; each step's derivative against the next smaller one's, in error bars per the Fisher paper's reference scale of the parameter, on DC1's mask). The shifts: stable to 1e-7 to 4e-6 from 1e-8 to 1e-5; from 1e-4 to 2e-3 the derivatives in the second and eighth shifts jump by up to 0.14, the same in both and the same with the Limber projection everywhere: The lensing efficiency's grid starts at the table's top plus the largest positive shift, and moves when a step makes the stepped shift the largest (the site's `cosmolike/redshift_spline.c`, suspected bug 3). The biases: stable to 1e-11 to 1e-8 from 1e-4 to 5e-3; at 0.011 and above, the derivatives in the second and fifth biases jump by 0.01 to 0.06, and the jumps vanish with the Limber projection: The non-Limber spectra freeze each bin adaptively, at a relative tolerance of 0.002 for clustering and 0.01 for galaxy-galaxy lensing (`C_cl_tomo`, the site's `cosmolike/cosmo2D.c`), so the vector is piecewise smooth in the biases at that scale.

| The Fisher paper's steps | Photo-z shifts | Biases 1, 6, 7, 8 | Biases 2, 3, 4, 5 |
|---|---|---|---|
| Step (reference scale) | 2.9e-9 to 7.3e-7 (0.003) | 0.0016 to 0.1 (0.1 or 0.15) | 0.0375 to 0.15 (0.1 or 0.15) |
| Change of the derivative near the step | 1.1e-7 to 3.5e-6 | 9e-12 to 2e-10 | 1.0e-3 to 2.5e-2 |

So the paper's step search placed the shifts' steps below the grid's jumps, where they are stable to a few 1e-6 of an error bar, and the biases' steps of 1, 6, 7, and 8 in a stable range, but those of 2 to 5 (0.0375 to 0.15) where the non-Limber freezing moves the derivative by up to 0.025 error bars per reference scale (the scan reaches 0.05; the steps of 0.1 and 0.15 are read at its end). In pycosmolike's own forecasts, bias steps from 1e-4 to 5e-3 are stable to 1e-8; the reproduction of the paper ([`tests/fisher_table1.py`](../../tests/fisher_table1.py)) keeps the paper's steps.

## Dec 16, 2026: Table 1, and the forecast under other covariances

**Table 1.** At the Fisher paper's MAP point, with the paper's steps (A_s and n_s by a 17-point fit across the challenge's `ref.scale`, H0, Ωb, and Ωm by the five-point regression, each nuisance parameter by the five-point stencil at its tuned step), σ8 in place of A_s, and the challenge's covariance file as the fixed input on DC1's mask ([`tests/fisher_table1.py`](../../tests/fisher_table1.py); the derivatives take 175 s on one thread). A few of the 154 values, against today's C and the paper:

| Probes, covariance, parameters | pycosmolike | Today's C | The paper (the 2025 code) |
|---|---|---|---|
| 3x2pt, non-Gaussian, FoM1 | 9024.9 | 9024.9 | 9248.9 |
| 3x2pt, non-Gaussian, FoM2 | 16396.2 | 16396.1 | 16514.1 |
| 3x2pt, non-Gaussian, FoM1 with priors | 61595.4 | 61595.5 | 61609.7 |
| 3x2pt, non-Gaussian, FoM2 with priors | 109654.8 | 109654.8 | 109217.3 |
| Cosmic shear, non-Gaussian, FoM1 | 77.0 | 77.0 | 75.5 |
| 2x2pt, non-Gaussian, FoM1 | 4564.2 | 4564.1 | 5002.9 |
| Clustering, non-Gaussian, FoM1 | 191.2 | 191.2 | 212.9 |

The differences from the paper's values (up to 10%) are those of today's code from the 2025 code ([`docs/versions.md`](../versions.md)); under `"dc1"` the vectors reproduce the paper's to Δχ² 0.0006.

**Other covariances, and the trace term** ([`dev/fisher_covariances.py`](../../dev/fisher_covariances.py)). The same derivatives under covariances computed by the package at full accuracy (DC1's maximum-likelihood point, massless neutrinos: [`docs/checks/covariance.md`](covariance.md), Dec 16, 2026), and with the trace term (1/2) tr(C⁻¹ ∂_i C C⁻¹ ∂_j C) added from the covariance's own derivatives in all 31 parameters (the data vector's model's covariance at low accuracy, with RSD in its Gaussian part, moved by `covariance_at` along a five-point stencil at the data vector's steps, at a quarter of `ref.scale` for A_s and n_s). 3x2pt, every parameter free:

| Covariance | Trace term | FoM1 | FoM2 | FoM1, priors | FoM2, priors | σ(σ8) | σ(Ωm) |
|---|---|---|---|---|---|---|---|
| The challenge's file | no | 9005.7 | 16383.3 | 61544.9 | 109611.3 | 0.01054 | 0.00730 |
| | yes | 9657.9 | 17199.7 | 63213.7 | 112626.6 | 0.01018 | 0.00716 |
| The forecast's | no | 9408.6 | 12557.5 | 49788.0 | 103065.2 | 0.01031 | 0.00909 |
| | yes | 9786.0 | 13038.8 | 50413.3 | 105378.6 | 0.01011 | 0.00892 |
| The data vector's model's | no | 9214.7 | 12434.7 | 49199.1 | 102155.0 | 0.01042 | 0.00911 |
| | yes | 9575.2 | 12897.9 | 49757.9 | 104339.5 | 0.01022 | 0.00895 |
| The model's, no alignments in the Gaussian part | no | 9271.4 | 12480.7 | 49417.2 | 102524.7 | 0.01039 | 0.00911 |
| | yes | 9638.0 | 12945.6 | 50003.5 | 104725.7 | 0.01019 | 0.00895 |
| The model's, Limber Gaussian part | no | 9275.3 | 12489.1 | 49654.2 | 102700.9 | 0.01038 | 0.00908 |
| | yes | 9641.4 | 12957.8 | 50265.2 | 104952.8 | 0.01018 | 0.00893 |
| The model's, no RSD (Dec 16's bias steps) | no | 9286.5 | 12499.2 | 49606.9 | 102656.7 | 0.01038 | 0.00907 |

(Rerun on Dec 17, 2026, with the bias steps of `pycosmolike.fisher.forecast_steps`, from 1e-4 to 5e-3; with the plan's own steps of Dec 16, every figure was within 0.25%, FoM1 under the challenge's file 9024.9. The covariance's derivatives in the biases, which the trace term takes, are the same under the two sets of steps within 4.4e-5 of their largest entry.)

So, at DC1's point: The covariance's following the data vector's model moves FoM1 by 2.1% from the forecast's (the alignments in the Gaussian part, which change the covariance's diagonal by up to 51%, move it by 0.6%, RSD by 0.6% (with Dec 16's steps), and the non-Limber Gaussian part, with RSD, by 0.7%); the challenge's file, a different covariance code and survey, gives FoM2 31% above the package's, from a smaller σ(Ωm). The trace term raises FoM1 by 4–7% and FoM2 by 4–5%. The trace term is an upper estimate of the parameter dependence's information for a Gaussian likelihood, and the covariance's derivatives are at low accuracy and massless neutrinos while the data vector's are at 0.06 eV; with the challenge's file, the trace term is the model's derivatives applied to a covariance of another code.
