# Changelog

The dated development notes, newest first. What the package covers today is in [`docs/status.md`](status.md), and the measurements in [`docs/checks/`](checks/) and [`docs/speed.md`](speed.md).

## Dec 22, 2026

- **The provider:** `likelihood_tables` reads `w` and `wa` (until now, w = -1 whatever the point said), and takes another nonlinear power (`nonlinear`: a `halofit_version` of CAMB's, or EuclidEmulator2).
- **The lens bins' photo-z stretch** is a parameter, `<prefix>STRETCH_L<i>`.
- **More of the vector's model in the covariance,** three options off by default: the lenses' magnification in every part, the linear alignments in the super-sample and connected parts, and the baryonic suppression of the connected part ([`tests/cov_model_options.py`](../tests/cov_model_options.py)).
- **The super-sample part,** two options off by default: the response to the long mode's tidal field (`tidal`), and the long mode's variance on the flat or the full sky (`long_mode`; [`tests/cov_super_sample.py`](../tests/cov_super_sample.py)).
- **Two codes' covariances compared without a data vector** ([`dev/cov_measures.py`](../dev/cov_measures.py)), at a point and in their change between points.
- **The survey in Cobaya** (`covariance_survey`), and refusals by name: of a choice's value that is no choice (`rsd: "none"`), of a survey whose lengths or area do not fit, and of an expansion of the inverse on other rows than the likelihood's mask.
- **The best fit** to a data vector, by Gauss-Newton steps, with priors and a covariance fixed or updated at each iteration (`best_fit`; [`tests/fisher_unit.py`](../tests/fisher_unit.py)).
- **Refused rather than ignored:** a gravity parameter in a point whose tables were not made with it; in Cobaya, one without the option `gravity`, and a w or wa of the run that the option does not name; held super-sample responses in Cobaya without the point to hold them at (`covariance_held_at`).
- **A bias that evolves within a bin** (`tracers.bias_model`) is followed by `nonlinear_bias: tree_level` and `survey_mean: local`, which took its amplitude for a constant.
- **A data vector smooth in the parameters:** `accuracy.nonlimber_tolerance` sets where γt and w go over from the non-Limber sums to Limber, 0 at one fixed multipole, and `accuracy.source_edge` takes a redshift, which leaves out the step where the n(z) table cuts off a source bin. By default both jump as the parameters move, which hides the last steps of a fit ([`docs/checks/fisher.md`](checks/fisher.md)).
- **A coordinate descent** beside `best_fit`, for any function of the point (`coordinate_descent`); a stop of `best_fit` on the decrease it still expects (`decrease`), for a vector whose numerical noise hides the last steps; and samples of the posterior to second order (`dali_samples`; [`docs/checks/fisher.md`](checks/fisher.md)).
- **An accuracy between the coarse one and full accuracy** for the covariance, `low="middle"`, and why the coarse one makes the error of Ω_m too small ([`docs/checks/covariance.md`](checks/covariance.md), [`tests/cov_accuracy.py`](../tests/cov_accuracy.py)).
- **The core's times term by term** beside the package's ([`docs/speed.md`](speed.md)): the vector 1.8 times and the covariance 1.6 times as fast as the C on one thread, side by side.
- **Each piece tested by itself** ([`tests/pieces.py`](../tests/pieces.py)): 16 pieces of the vector and the covariance against their definitions written out in the test (the super-sample shells' responses, in `cov_choice_sets.py` and `cov_second_order.py`).
- **Gravity and growth beyond w0 and wa:** `GravityProvider` changes any tables' growth and the deflection of light, by μ and Σ, a growth index, a background of the growth's own, or Hu & Sawicki's f(R), in the data vector, CMB lensing, the covariance, and Cobaya ([`pycosmolike/cosmology/gravity.py`](../pycosmolike/cosmology/gravity.py), [`tests/gravity.py`](../tests/gravity.py)).
- **Nonlinear galaxy bias and TATT in the super-sample and connected parts,** at tree level: the choices `nonlinear_bias: "tree_level"` and `alignments: "tatt"` ([`pycosmolike/covariance/nonlinear.py`](../pycosmolike/covariance/nonlinear.py), [`tests/cov_second_order.py`](../tests/cov_second_order.py)).
- **Angular bins on the flat sky, or at their mean angles:** `layout.sky` and `layout.angular_bins`, and the covariance's choice `sky`. At DC1's maximum-likelihood point, the flat sky moves the vector by Δχ² = 0.04; the mean angles in place of the averages, by 28, of which w alone gives 24 ([`tests/angular_bins.py`](../tests/angular_bins.py)).
- **A likelihood with CMB lensing's band powers and systematics templates** (`JointLikelihood`), the amplitudes sampled or marginalized, saved to one file that Cobaya's adapter reads (`joint_file`; [`tests/joint_likelihood.py`](../tests/joint_likelihood.py)).
- **A warning** for parameters with the tracers' prefix that nothing reads: a misspelled name, a bin that the survey does not have, or a model left off. Another for alignment amplitudes that the model in use ignores (`A2_<i>` and `BTA_<i>` under NLA, `A1_3` and above under the power law), and an error that names a cosmological parameter left out.
- **The challenge's covariance files, reproduced:** their inputs and CosmoCov's recipe, traced one setting at a time ([`docs/checks/covariance.md`](checks/covariance.md)), as the choices `response`, `survey_mean`, and `connected`; named sets of choices, `"cosmolike"` and `"cosmocov"`; and the super-sample part with its response held, `super_sample` ([`tests/cov_choice_sets.py`](../tests/cov_choice_sets.py)).
- **The magnification of 2025:** `accuracy.nonlimber_magnification: nz_range` reproduces w in the challenge's magnified real-space vector, made with an error of the core that its commit ad317e3 corrected ([`docs/versions.md`](versions.md); [`tests/nonlimber_magnification.py`](../tests/nonlimber_magnification.py)).
- **A parameter's profile** and its interval (`profile`), and a best fit with ln det C in what it minimizes (`log_determinant`), for a covariance that follows the point ([`tests/fisher_unit.py`](../tests/fisher_unit.py)).
- **The covariance expanded around a point** (`CovarianceExpansion`), or its inverse, to first or second order, for a likelihood that follows the cosmology ([`dev/expansion_check.py`](../dev/expansion_check.py)).
- **CMB lensing beside the 3x2pt vector,** a prototype: band powers of its cross-spectra and auto-spectrum, with the linear alignments and the calibration, and the joint covariance's three parts, in both spaces ([`tests/cmb_covariance.py`](../tests/cmb_covariance.py), [`dev/cmb_gain.py`](../dev/cmb_gain.py)).
- **Flexion's spectra** and their signal-to-noise ratio, a prototype ([`tests/flexion.py`](../tests/flexion.py)).
- **The single-bin check:** on the full sky, the mocks and the likelihood recover the known bias of an amplitude under each treatment of the covariance ([`tests/single_bin.py`](../tests/single_bin.py)).
- **The χ² to second order:** `second_derivatives` and `dali_chi2`, the data vector taken to second order around the point ([`docs/checks/fisher.md`](checks/fisher.md)).
- **A fit's shift and scatter:** `parameter_shifts`, for a residual of the data vector, and `fit_scatter`, for a fit made with another covariance than the data's ([`tests/fisher_unit.py`](../tests/fisher_unit.py)).

- **Fixed:** a Fourier-space model's covariance in `CovarianceFunction` and `run_design`, which computed the real-space one; `covariance_at`, which kept the last point's `w` and `wa` when a point gave none (its own CAMB run, `tables: "forecast"`); one `FeedbackProvider` inside another; mocks with B modes on nodes ([`tests/cov_points_state.py`](../tests/cov_points_state.py)).
- **Fixed:** Cobaya's `covariance: model`, which stopped when the likelihood was given its nuisance parameters alone (the cosmology now comes from the tables); a photo-z shift that moves a bin to z = 0 (a source bin of DC1's at -0.01), which ended the process in the covariance and is now refused by name, or computed with the choice `nz_at_zero: "keep"` (Cobaya gives a refused point zero likelihood, so its log now warns that the prior is cut); a covariance that a refused point left half moved, which now computes nothing until it is moved again; and `model_differences` on alignments that only the covariance has, which it said followed the vector.
- **Across the prior:** the real-space vector at 100 points of the challenge's prior, within Δχ² 1.6e-7 of the C's ([`tests/vector_points.py`](../tests/vector_points.py); [`docs/checks/real-space.md`](checks/real-space.md)).
- **Documents:** the covariance's choices in one table ([`docs/covariance-options.md`](covariance-options.md)), and the README's examples run as one test ([`tests/readme_examples.py`](../tests/readme_examples.py)).
- **Speed:** a covariance with TATT alignments takes 45 s in place of 1,728 s (real space, low accuracy, 4 threads), bit for bit: The terms beyond NLA were plain Python loops, and are kernels now ([`tests/cov_tatt.py`](../tests/cov_tatt.py)). A TATT data vector takes 0.57 s at a new cosmology in place of 3.0 s in real space, and 0.24 s in place of 2.0 s in Fourier space ([`docs/speed.md`](speed.md)).
- **Changed:** `Covariance.compute` takes the model's space when none is given (it took real space, also for a Fourier-space model), and `MockGenerator` the result's.
- **Cobaya:** the option `covariance_choices`, and the external suppression passed on to the covariance.

## Dec 17, 2026

- **Speed.** In the classes, the real-space sums over multipoles are BLAS products, and the Limber power reads take one logarithm per multipole and one per node. The steady real-space vector is about a fifth faster, 0.176 s on one thread of a cluster node, and every vector stays within the tolerance.
- **Band averages by default.** The Fourier vector takes the (2ℓ + 1)-weighted average of each band (`layout.fourier_bands`), as the covariance does. The band centers stay an option, which a Fourier `.dataset` takes by itself.
- **The HOD's covariance made positive definite,** with an HOD fitted to DC1's lens densities ([`tests/params/hod_dc1_density.json`](../tests/params/hod_dc1_density.json)), or with the lens noise from the HOD's own density (`lens_noise`). The connected part can take the HOD's own one-halo term (`hod_connected`).
- **Exact derivatives** (`pycosmolike.autodiff`) cover the lens probes too.
- **The "swap" mode in a real use:** the Fisher paper's 31 derivatives with and without RSD side by side ([`dev/fisher_two_models.py`](../dev/fisher_two_models.py), 149 evaluations and 298 switches) take 185 s against 283 s, 0.33 s saved a switch. The two modes' derivatives agree to 6e-14 of the largest, not bit for bit, since the joint function's regression fits the two vectors together. The default stays "setup."

## Dec 16, 2026

- **The covariance on the data vector's own model,** at any point: `covariance_from_model` and `covariance_at`, which keeps the matter tables while the cosmology stays (a nuisance move takes 144.7 s in place of 265.3 s at full accuracy, bit for bit). With RSD in clustering's Gaussian part: the Limber RSD window, and the exact Kaiser term below the non-Limber cutoff.
- **New options and modules:** RSD as a switch (`tracers.include_RSD_GG`), `gaussian_nodes` (the Gaussian blocks 10 times faster, the spectra twice), Fisher forecasts, a likelihood whose covariance follows the point, realizations, mocks (measured spectra at ℓ ≤ 300, the rest Gaussian), exact derivatives, and the HOD in the covariance.
- **Each model with its own state,** the "swap" mode: Several models alternate in one process, each result identical, bit for bit, to a single model's, and a switch costs 0.006 s instead of 0.55 s ([`tests/model_state.py`](../tests/model_state.py)).
- **Fixed: the run-mode latch.** The translation's `Pdelta` keeps the linear spectrum from the first time a linear model calls it, as the C's static does, and nothing reset it. A nonlinear model set up after a linear one in the same process then read the linear spectrum in the covariance's code (the classes' data vectors do not go through it). Every setup now resets it ([`tests/model_state.py`](../tests/model_state.py)).

## Dec 8, 2026

- **The halo model's alignments and the HOD galaxy spectra** run in the real-space vector: within 5.3e-14 and 2e-14 of an error bar of the translation. Against the C, the HOD's γt and w differ by Δχ² 2.9e-20, where its builds differ by up to 2.8e-20.

## Dec 7, 2026

- **Cobaya:** [`tests/cobaya_point.py`](../tests/cobaya_point.py) runs the adapter with Cobaya 3.5.7.

## Dec 3, 2026

- **The classes against the translation:** DC1's six data vectors and its covariance, at low and full accuracy, were identical bit for bit to the translation's. The same day, a vectorized exponential (`exp_row` in [`pycosmolike/kernels/_accel.py`](../pycosmolike/kernels/_accel.py), within one unit in the last place of the C library's) made the covariance 14% faster on one thread, and the results have been within the tolerance since.
- **Beyond DC1:** TATT, one-loop bias, the linear power spectrum, the Akima reconstruction of the n(z), Limber everywhere, the baryonic principal components, and the tables from Python's FAST-PT give the translation's results to within 6e-14 of an error bar.
- **TATT in the covariance's Gaussian part** gives the translation's results. The translation takes 28 minutes for three rows at low accuracy, where the C takes under 2; the package's own time was not measured.
- **Baryons in Cobaya:** a theory block's suppression S(k, z) of the nonlinear power (`external_baryon_suppression`) is applied as cocoa_roman_real applies it, checked with a stand-in for Cobaya.
