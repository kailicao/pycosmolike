# Independent checks

## The current result

Against codes that share nothing with CosmoLike (Dec 17, 2026, in real space, at DC1's maximum-likelihood point and at the forecast's fiducial point, the cosmology and biases of the Roman project's `configuration` with no nuisance shifts and no alignments): The data vector agrees with the Core Cosmology Library's within 0.7 and 1.1 error bars at most (Δχ² 15 and 35 under DC1's covariance, over 1,950 entries), with medians of 0.4% to 1.6% by probe; the covariance's Gaussian part agrees with OneCovariance's within 0.06 error bars at most (0.5% at the diagonal's median, 6% at most), and the whole covariance within 0.3 error bars, the super-sample part differing most, in γt and w by where along the line of sight each code subtracts the galaxy counts' response (with OneCovariance's placement, within 8% in lens bins 3 to 8). A Δχ² of 15 over 1,950 entries is well inside the χ² distribution's spread (about 62), but it is a systematic shift of the model, not noise, so it is the size of the modeling choices below, not a bound on the package's errors. These are agreements between different codes with different approximations, not reproductions: Each setting that could not be matched is listed below with its reason.

## Dec 17, 2026: the Core Cosmology Library (CCL) on the data vector

[`dev/ccl_check.py`](../../dev/ccl_check.py), in an environment of its own with pyccl 3.3.6 (BSD-3-Clause; made by [`dev/install_checks.sh`](../../dev/install_checks.sh)), which serves the check only: The same survey (DC1's n(z) with the photo-z shifts, the linear biases, NLA alignments, the shear calibration), the same angular bins, and the same point, computed by CCL's own tracers, projections, and Hankel transforms, then averaged over each angular bin as CosmoLike's bin-averaged Legendre sums are. Two levels: "provider," in which CCL reads the nonlinear matter power spectrum that pycosmolike reads (CAMB's tables), so that the difference is the projections', the kernels', and the background's; "camb," in which CCL runs CAMB itself, so that the difference is the whole chain's. Below ℓ = 200, the clustering and galaxy-galaxy lensing spectra are CCL's non-Limber FKEM with the provider's linear spectrum. RSD enter clustering alone, as in CosmoLike (`include_RSD_GG`; its γt has none): CCL's lens tracers carry RSD in w and not in γt (since Dec 17, 2026, after a review; with RSD in γt too, the Δχ² were 15.2 and 34.8, and γt's median 0.7% at DC1's point).

| Point | Level | Δχ² | Largest, in error bars | Median fractional difference: ξ+, ξ−, γt, w |
|---|---|---|---|---|
| DC1's maximum likelihood | provider | 15.2 | 0.72 (γt) | 1.6%, 1.4%, 0.6%, 0.4% |
| DC1's maximum likelihood | camb | 15.6 | 0.74 (γt) | 1.6%, 1.4%, 0.6%, 0.4% |
| The forecast's fiducial point | provider | 34.7 | 1.12 (γt) | 1.4%, 1.3%, 0.6%, 0.6% |
| The forecast's fiducial point | camb | 35.2 | 1.14 (γt) | 1.4%, 1.3%, 0.6%, 0.6% |

The two levels agree with each other far better than either with pycosmolike, so the differences are the projections', not the power spectrum's. The comoving distances agree to 1.7e-6. The largest fractional differences (up to 1,600 in γt) are where γt changes sign; in error bars they are small. In Limber alone (`--l-limber 0`), w is off by up to 1.4 error bars, so most of the remaining difference in w is the non-Limber and RSD terms below.

**Not matched, and why:**

- **CosmoLike's non-Limber w(θ) and γt** (the Fang et al. (2020a) split, with the Kaiser term in w): below ℓ = 200, CCL's FKEM, a different non-Limber method, so the two differ by the methods' non-Limber parts.
- **ξ± and γt by FFTLog:** CCL's full-sky Legendre sum takes about 9 minutes a γt spectrum and has no ξ±, so they use CCL's flat-sky FFTLog, a sign-changing spectrum transformed as (C + D) − D, while CosmoLike's are full-sky Legendre sums; w uses CCL's full-sky sum.
- **The n(z) reconstruction:** CosmoLike's histograms upsampled with Akima splines against CCL's linear interpolation of the same histograms, shifted.
- **The alignments' growth:** CosmoLike's NLA amplitude takes its own growth table; CCL computes its own.

## Dec 17, 2026: OneCovariance on the covariance

[`dev/onecov_check.py`](../../dev/onecov_check.py), with OneCovariance (Reischke et al. 2025, its GitHub commit 1eb8175 of Nov 4, 2026, in an environment of its own, made by [`dev/install_onecov.sh`](../../dev/install_onecov.sh); its repository states no license, so it is run and compared, and never copied or kept): The forecast's covariance (`covariance_from_forecast`: the C's own survey and model, no photo-z shifts, shear calibration, or alignments, linear bias) at full accuracy, against OneCovariance's for the same survey (DC1's n(z), area, densities, and shape noise), cosmology, linear biases (a redshift-independent bias per bin, which replaces its halo occupation), and bin-averaged angular bins. Two levels: "spectra," in which OneCovariance reads pycosmolike's own angular spectra, so that its Gaussian part checks the projection to angular bins and the noise terms alone; "model," in which OneCovariance computes its own spectra and non-Gaussian parts (its halo model, Takahashi's Halofit).

| Point | Level | Part | Diagonal, median / largest fractional difference | Largest, in units of sqrt(C_ii C_jj) |
|---|---|---|---|---|
| DC1's maximum likelihood | spectra | Gaussian | 0.65% / 6.0% | 0.054 |
| DC1's maximum likelihood | model | Gaussian | 0.45% / 6.0% | 0.054 |
| | | super-sample | 28% / 136% | 0.27 |
| | | connected | 7.5% / 377% | 0.041 |
| | | total | 1.3% / 29% | 0.29 |
| The forecast's fiducial point | model | Gaussian | 0.40% / 5.0% | 0.042 |
| | | super-sample | 25% / 153% | 0.24 |
| | | connected | 7.5% / 690% | 0.055 |
| | | total | 1.2% / 27% | 0.27 |

The Gaussian parts agree to the projection's accuracy: The differences are largest at the largest angles of ξ+ (1% to 2%), and OneCovariance with 1,000 multipole bins in place of 300 gives the same to four digits, so they do not come from its binning. The connected parts' diagonals are in a ratio of 0.91 to 1.22 by angle where the connected part matters. The super-sample parts differ most in γt, where pycosmolike's is 2.8 to 4.4 times OneCovariance's (in ξ+, 0.84 to 1.35; in ξ−, 1.11 to 1.47; in w, 0.56 to 1.25): The difference in γt and w is the count term's radial placement, measured below.

**The super-sample part's count term** (Dec 17, 2026, [`dev/ssc_count_term.py`](../../dev/ssc_count_term.py)). A galaxy field's super-sample factor has two terms: the matter response, and the count term from dividing counts by their survey mean. The two codes place the count term differently along the line of sight:

- **CosmoLike (`ssc_shell_response_cov`):** (U_A + U_B)(χ) C_AB(ℓ), the response of each catalog's mean count over the whole bin times the whole projected spectrum.
- **OneCovariance, with a redshift-dependent bias:** W_A W_B (b_A + b_B) P/f_K², subtracted shell by shell with the matter term's own radial weight.

Both give the same response to a uniform long mode, since U integrates to b. The super-sample part, though, integrates σ_b²(χ) Φ_i Φ_j shell by shell, so the two forms part where the uniform response nearly cancels, as b approaches the matter response.

Measured at both points: The γt count term's integral grows from 0.39 to 0.92 of the matter term's from lens bin 1 to bin 7. With CosmoLike's form, the ratio to OneCovariance grows with it. With the count term placed as OneCovariance places it, the γt and w super-sample parts agree with OneCovariance's within 8% in lens bins 3 to 8 (within 33% in bins 1 and 2), as ξ± do (1.11 to 1.32, with no count term):

| Lens bin | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| γt, CosmoLike's form / OneCovariance | 1.55 | 1.74 | 2.18 | 3.09 | 7.15 | 16.7 | 66.5 | 13.7 |
| γt, the local form / OneCovariance | 1.33 | 1.19 | 1.08 | 1.05 | 1.02 | 1.03 | 1.03 | 1.01 |
| γt, the count term over the matter term (a uniform mode) | 0.39 | 0.47 | 0.54 | 0.60 | 0.68 | 0.77 | 0.92 | 1.26 |
| w, CosmoLike's form / OneCovariance | 3.27 | 9.84 | 1.27 | 0.75 | 0.58 | 0.55 | 0.59 | 0.46 |
| w, the local form / OneCovariance | 0.81 | 1.24 | 1.03 | 1.01 | 1.00 | 1.00 | 1.00 | 1.00 |

These are the diagonal's medians at DC1's maximum-likelihood point. At the fiducial point, the local form gives 1.00 to 1.31 in γt and 0.77 to 1.21 in w. pycosmolike keeps CosmoLike's form, as the C has it. Which form the estimators call for (counts normalized over the whole bin, or shell by shell) is a question for the developers.

**Not matched, and why:**

- **The halo models** behind the super-sample and connected parts (mass function, bias, concentration, the response's form): each code's own, as each code's own model is what it would be used with.
- **The survey window's variance:** each code's own (pycosmolike's from a spherical cap of the survey's area).
- **The non-Limber clustering:** At the "spectra" level OneCovariance reads pycosmolike's non-Limber spectra; at the "model" level its own spectra are not CosmoLike's non-Limber ones.
- **The "total" at the "spectra" level** holds the Gaussian part alone (OneCovariance computes no non-Gaussian part on given spectra), so it is not compared.
