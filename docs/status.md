# Status

What `main` covers, how far each part is checked, and which option to take for which use. The dated development notes are in [`docs/changelog.md`](changelog.md), and the measurements behind each statement in [`docs/checks/`](checks/).

Three terms recur. *The translation* is the line-by-line Python translation of CosmoLike's C, kept whole on the branch `legacy`. *The builds' spread* is how far the C's own results move between four builds of the same sources ([`docs/checks/noise-floor.md`](checks/noise-floor.md)). *The tolerance* is the package's own limit against the translation: Δχ² at most 1e-18, and no entry off by more than 1e-9 of an error bar.

## What is covered

| Part | How far it is checked |
|---|---|
| DC1's data vectors, real and Fourier space | Within the tolerance of the translation, which agrees with the C within the builds' spread, except ξ± at the smallest angles and a few γt entries (Known limitations). Frozen references: [`tests/test_references.py`](../tests/test_references.py). |
| DC1's covariance, real and Fourier space | Frozen, with a limit of its own against the translation: elements within 5e-4 relative, a χ² within 3e-5 ([`docs/checks/covariance.md`](checks/covariance.md)). Against the C, within the builds' spread at full accuracy, except the Fourier non-Gaussian diagonal (Known limitations). |
| The covariance away from DC1's point, with the C's own choices (`covariance_from_forecast`) | Against the C at nine points, at low accuracy ([`docs/checks/covariance.md`](checks/covariance.md)). |
| The covariance on the data vector's own model (`covariance_from_model`: alignments, RSD, calibration, massive neutrinos) | The C does not compute it: frozen at five points, and tests of its own; `model_differences` lists what follows the vector's model and what does not ([`docs/checks/covariance.md`](checks/covariance.md)). |
| Fisher forecasts | The Fisher paper's Table 1, as today's C computes it, within 1.2e-4 ([`tests/fisher_table1.py`](../tests/fisher_table1.py)). |
| TATT alignments, one-loop bias, baryonic principal components, linear power, Limber everywhere | Within the tolerance of the translation; with TATT, the A2 term differs from the C (Known limitations). |
| The halo model's alignments (Fortuna et al. 2021) | Within the tolerance of the translation, and of the C within the builds' spread apart from ξ±. |
| The HOD galaxy spectra in the data vector | Within the tolerance of the translation, at the edge of the builds' spread. |
| A likelihood whose covariance follows the point, realizations, a design of points, templates, feedback scenarios | Tests of their own ([`tests/README.md`](../tests/README.md)), with no counterpart in the C. |
| Gravity, flat-sky or centered angular bins, nonlinear bias and TATT in the covariance's non-Gaussian parts, the tidal response, the fits and their profiles | Tests of their own ([`tests/gravity.py`](../tests/gravity.py), [`angular_bins.py`](../tests/angular_bins.py), [`cov_second_order.py`](../tests/cov_second_order.py), [`cov_super_sample.py`](../tests/cov_super_sample.py), [`fisher_unit.py`](../tests/fisher_unit.py)); not compared with the C, nor with another code but where a test says so. |
| Data vector and covariance against independent codes | The Core Cosmology Library and OneCovariance ([`docs/checks/independent.md`](checks/independent.md)). |

Five parts are prototypes: the HOD in the covariance, exact derivatives (`pycosmolike.autodiff`), mocks (`pycosmolike.mocks`, without the connected part), and CMB lensing (`pycosmolike.cmb_lensing`, and `pycosmolike.covariance.cmb` for its covariance beside the 3x2pt vector's), and flexion's spectra (`pycosmolike.flexion`).

## Which option for which use

A setting such as `tracers.IA_model: 1` goes in the YAML, or as a keyword: `Config.from_dataset(folder, file, tracers={"IA_model": 1})`. "The choice `x: y`" is `covariance_from_model(model, params, choices={"x": "y"})`. A name with `<prefix>` is an entry of `params` (`roman_` for DC1); a misspelled one draws a warning, and the parameter it was meant for takes its default (0, or 1 for a linear bias or a stretch). So does an alignment amplitude other than 0 that the model in use ignores. A name without the prefix draws none, but `likelihood_tables` stops on a missing cosmological parameter and names it. Four have defaults: `mnu` (0.06 eV), `tau`, `w`, and `wa`.

### The data vector

| Use | Take |
|---|---|
| Reproduce the challenge's Fourier vector | `layout.fourier_bands: centers`, which a Fourier `.dataset` takes by itself, and `layout.ggl_exclude: [[7, 0], [7, 1]]`, which it does not; the tables with `likelihood_tables(params, kmax=20.0, space="fourier")` |
| Analyze measured band powers | `layout.fourier_bands: averages`, the default |
| Reproduce the June 2025 code | `accuracy.cosmolike_version: dc1`, with CAMB 1.5.9; for the derivative in the largest photo-z shift, also `accuracy.source_edge: fixed`; for w with magnification, `accuracy.nonlimber_magnification: nz_range` ([`docs/versions.md`](versions.md)) |
| Dynamical dark energy | `w` and `wa` among the point's parameters, which `likelihood_tables` reads |
| Another nonlinear matter power | `likelihood_tables(params, nonlinear=...)`: a `halofit_version` of CAMB's, or `"euclidemu2"`, with that package installed |
| A lens n(z) wider or narrower than the file's | `<prefix>STRETCH_L<i>`, about each bin's mean redshift; the covariance refuses a stretch or a photo-z shift that moves a bin to z = 0 (DC1's first source bin, below about -0.005), unless the choice `nz_at_zero` is `"keep"`; under Cobaya, a refused point has zero likelihood, with a warning in the log |
| The angular bins on the flat sky, or at their mean angles | `layout.sky` and `layout.angular_bins`; the covariance's choice `sky` |
| TATT alignments | `tracers.IA_model: 1`, with `<prefix>A2_1` and `A2_2` (the amplitude and the redshift slope) and `BTA_1`; with these at 0, NLA's result |
| The halo model's alignments | `tracers.include_halo_IA: 1`, with NLA, `twopoint.adopt_limber_gs: 1`, and no HOD; parameters `<prefix>IA_HALO_A1H`, `IA_HALO_ETA1H`, `IA_HALO_ZPIVOT`, `IA_RED_1` to `IA_RED_4`, and `IA_HOD_1` to `IA_HOD_6` |
| An HOD in place of galaxy bias | `tracers.include_HOD_GX: 1`, with `twopoint.adopt_limber_gs` and `adopt_limber_gg` 1; parameters `<prefix>HOD_LGMMIN_<i>`, `HOD_SIGMA_LGM_<i>`, `HOD_LGM1_<i>`, `HOD_LGM0_<i>`, `HOD_ALPHA_<i>`, `HOD_FC_<i>`, and `HOD_GC_<i>` for lens bin `<i>` |
| Gravity and growth beyond w0 and wa: μ and Σ, a growth index, a background of the growth's own, f(R) | `model.update(p, GravityProvider(likelihood_tables(p), p))`, with `mu0`, `sigma0`, ... in `p` (`cosmology.GravityProvider`, around any tables), and the Cobaya adapter's `gravity`; scales below the horizon, and no screening; the nonlinear power by halofit's change (the default), by the boost at the same linear power, or by the linear ratio ([`tests/gravity.py`](../tests/gravity.py)) |
| Baryons by principal components | `likelihood.use_baryon_pca` and `baryon_pca_file`, with the amplitudes `<prefix>BARYON_Q1` to `Q4` |
| FAST-PT tables from Python | `tracers.IA_code: 1`, with the tables `IA_PS` and `bias_PS` given at each point |
| CMB lensing's cross-spectra and auto-spectrum beside the 3x2pt vector | A prototype: `cmb_lensing.cmb_lensing_vector`, and `covariance.cmb.joint_covariance` with the reconstruction noise given; Limber; `joint.JointLikelihood` reads the bands and their covariance, in Cobaya through `joint_file` ([`dev/cmb_gain.py`](../dev/cmb_gain.py) forecasts with it) |
| Flexion's spectra, and their signal-to-noise ratio against area, depth, and the highest multipole | A prototype: `pycosmolike.flexion`, with a Gaussian covariance and the noise per galaxy given |

### The covariance

| Use | Take |
|---|---|
| DC1's survey with the C's own choices, not the challenge's covariance file, which another code made ([`docs/checks/covariance.md`](checks/covariance.md)) | `covariance_from_forecast(roman_dc1_settings(params), folder)`, `folder` the one that holds `dc1_real/`; massless neutrinos, whatever the point says |
| A covariance for a forecast or a fit | full accuracy, the default; `low="middle"` where time counts (every error of DC1's forecast within 0.3%, at a quarter of the time in real space and half in Fourier space); `low=True` only to try a script (in a real-space forecast of three parameters, it makes the error of Ω_m 14% too small, by its cut of the multipoles at 4,096; [`docs/checks/covariance.md`](checks/covariance.md)) |
| Any other choice of the covariance | the list in [`docs/covariance-options.md`](covariance-options.md) |
| A covariance consistent with a data vector | `covariance_from_model(model, params, choices={"neutrinos": "cb"})` (without the choice, massive neutrinos are refused, and `mnu` is 0.06 eV unless the point gives it), then `covariance_at` for other points |
| A covariance at many points | `covariance_at`, which keeps the matter tables while the cosmology stays; `gaussian_nodes` for faster Gaussian sums, which moves a χ² by about the builds' spread |
| Magnification in the covariance | the choice `magnification: "model"`; without it, a nonzero `<prefix>BMAG_<i>` is refused |
| Alignments in the super-sample and connected parts | the choice `alignments: "linear"` (NLA, or TATT's A1 term), or `"tatt"` (A2 and B_TA too, at tree level) |
| Nonlinear galaxy bias in the super-sample and connected parts | the choice `nonlinear_bias: "tree_level"` (b2 and bs2); in the Gaussian part, `spectra: "model"` |
| The tidal response in the super-sample part; the long mode on the flat or the full sky | the choices `tidal: "tree_level"` and `long_mode` ([`docs/checks/covariance.md`](checks/covariance.md)) |
| The C's own covariance choices, or CosmoCov's as in the challenge's covariance files | `choices="cosmolike"`, `choices="cosmocov"` ([`docs/covariance-options.md`](covariance-options.md)) |
| The super-sample part with its response held from point to point | the choice `super_sample: "response_held"` |
| Massive neutrinos in the covariance | the choice `neutrinos: "cb"`; without it, a nonzero `mnu` is refused, and `mnu` is 0.06 eV unless the point gives it |
| Baryonic feedback in the connected part | tables from a `FeedbackProvider` ([`tests/feedback.py`](../tests/feedback.py)), and the choice `feedback: "suppress"`; the super-sample part follows the suppressed power by itself |
| The HOD in the covariance | the choice `galaxies: "model"`, with an HOD that matches the survey's density, or `lens_noise: "hod"` |

### Forecasts, fits, and likelihoods

| Use | Take |
|---|---|
| The shift a systematic effect causes in a fit | `pycosmolike.fisher.parameter_shifts` |
| What a fit loses with another covariance than the data's | `pycosmolike.fisher.fit_scatter` |
| The best fit to a measured vector, priors included | `fisher.best_fit`, the covariance fixed or updated at each iteration; a local minimum with the linear model's errors, not a sampler. For fits, `accuracy.nonlimber_tolerance: 0` and an `accuracy.source_edge` a little below the n(z) table's top (3.99 for DC1) make the vector smooth in the parameters ([`docs/checks/fisher.md`](checks/fisher.md)). `fisher.coordinate_descent`, for any function of the point, needs no derivatives and takes more evaluations |
| A parameter's profile, and the interval where it rises by a given amount | `fisher.profile`; with a covariance that follows the point, `log_determinant=True` adds ln det C |
| A covariance that follows the cosmology without a computation at each step | `fisher.CovarianceExpansion`, in `VaryingCovarianceLikelihood`; an expansion of the inverse needs `precision=True` and the same mask as `keep` ([`docs/checks/covariance.md`](checks/covariance.md)) |
| The χ² away from the point, beyond the Fisher matrix (DALI) | `pycosmolike.fisher.second_derivatives` and `dali_chi2`, with the covariance fixed; samples of its posterior by `dali_samples` ([`docs/checks/fisher.md`](checks/fisher.md)) |
| Systematics templates in a likelihood, their amplitudes sampled or marginalized | `templates.Templates` in `joint.JointLikelihood`; in Cobaya, `joint_file` |
| Forecasts' step sizes | `pycosmolike.fisher.forecast_steps` on the plan of [`tests/params/fisher_dc1_real.json`](../tests/params/fisher_dc1_real.json), given to `planned_derivatives`: exponents s of steps ref_scale/2^s, not steps; the Fisher paper's own steps only to reproduce the paper ([`docs/checks/fisher.md`](checks/fisher.md)) |

### Running several models

| Use | Take |
|---|---|
| Several models in one process | `pycosmolike.support.state.set_mode("swap")`; by default one model is active at a time, and `model.activate()` sets an earlier one up again |

## Known limitations

**Differences from the C beyond the builds' spread.**

- ξ± at the smallest angles, up to 2.6e-6 (Δχ² 7e-10): The Legendre derivatives are computed by another method ([`docs/checks/real-space.md`](checks/real-space.md)).
- γt entries, up to 4.1e-12, under the C's own noise floor; the cause is not settled ([`docs/checks/real-space.md`](checks/real-space.md)).
- The A2 term of TATT, up to 1.6e-5 of an error bar, about twice the spread ([`docs/checks/outside-dc1.md`](checks/outside-dc1.md)).
- The Fourier covariance's non-Gaussian diagonal at full accuracy, six to seven times the spread, from one radial shell where the C's extrapolation depends on rounding ([`docs/checks/covariance.md`](checks/covariance.md)).

**Difference from the translation beyond the tolerance.** b2 and bK nonzero together (12 cases of the option sweep), on vectors far from DC1's, at the level of rounding ([`docs/checks/real-space.md`](checks/real-space.md)).

**The 2025 code.** The version `dc1` reproduces the Fisher paper's vectors to Δχ² 0.0006 in real space and 0.0008 in Fourier space, not to rounding ([`docs/versions.md`](versions.md)).

**Band centers and band averages.** CosmoLike's Fourier vector, and the challenge's data, are at the bands' centers, while its covariance describes band averages. The two vectors differ by Δχ² 907 at DC1's maximum-likelihood point, and the centers' cosmological errors are 15% to 36% smaller, information that band powers do not hold ([`docs/checks/fourier-space.md`](checks/fourier-space.md)).

**What the covariance leaves out.** The super-sample and connected parts have no non-Limber projections or RSD, and no alignments unless `alignments` is `"linear"`, which leaves out TATT's A2 and B_TA there, or `"tatt"`; galaxy bias is linear in every part, unless the Gaussian part takes the vector's own spectra (`spectra: "model"`) and the other two take b2 and bs2 (`nonlinear_bias: "tree_level"`), where b3 and bK never enter; magnification is refused unless chosen ([`docs/checks/covariance.md`](checks/covariance.md)). `Covariance(settings, folder)` alone, without a model, needs a checkout of cocoa-cosmolike-core on Python's path; `covariance_from_forecast` and `covariance_from_model` need none.

**Inputs refused, with a `ValueError`,** which the C accepts: the 5x2pt probes, a lens-source pair outside the bins, a baryonic scenario of CosmoLike's library named in the configuration, and an accuracy boost of 0 or less ([`tests/guards.py`](../tests/guards.py)). A scenario enters as a provider instead (`pycosmolike.cosmology.FeedbackProvider`).

**The luminosity-function alignments** (`tracers.IA_redshift_evolution: 1`) are refused with a shear probe, since CosmoLike itself stops there ([`docs/checks/real-space.md`](checks/real-space.md)).

**Not covered or not compared:** CosmoLike's cluster interfaces; the CMB-lensing functions, which have no binding in the C to compare with; and a frozen reference for the halo model's choices (mass function, bias, and concentration), which are arguments of `HaloModel`.

## Speed

On one thread of a cluster node, the real-space vector takes 0.176 s (the C 0.336 s) and the full covariance 209.5 s (the C 279.1 s). The measurements are in [`docs/speed.md`](speed.md).

## Tested with

Python 3.13.18, NumPy 2.5.4, Numba 0.68.1 (llvmlite 0.50.0, TBB 2022.0), SciPy 1.18.1, and CAMB 2.0.5 (1.5.9 under `dc1`), with Cobaya 3.5.7 for [`tests/cobaya_point.py`](../tests/cobaya_point.py). The BLAS is Intel MKL 2025.0 or OpenBLAS 0.3.34. For the C references: GCC 13.3.0 and 13.2.0, pybind11 2.13.6, Armadillo 12.6.7, GSL 2.7.1, and FFTW 3.3.10.

The machines: an Intel Core i7-1165G7 under Ubuntu 24.04.5 (WSL2), and a node of the Ohio Supercomputer Center's Cardinal cluster (Intel Xeon CPU Max 9470, Red Hat Enterprise Linux 9).

## The classes and the translation

Most of the model is computed by the classes, with their numerics in [`pycosmolike/kernels/`](../pycosmolike/kernels/): the samples, the cosmology's interpolation, the tracers, the two-point functions, the data vector, the likelihood, and the covariance's setup and assembly. Three pieces still run the translation's code in [`pycosmolike/_translated/`](../pycosmolike/_translated/): the FAST-PT tables, the halo model, and the covariance's spectra, windows, halo-model integrals, and projections. That code keeps its state in module-level structures, which is why one model is active at a time.

[`_translated/`](../pycosmolike/_translated/) holds only what these paths run. The rest of what its files name is a stub that raises `NotImplementedError`, and no option of the configuration reaches one.

To read the code from the top, start with [`model.py`](../pycosmolike/model.py), which builds a point's model and calls the families in order. Each family's [`__init__.py`](../pycosmolike/__init__.py) says which of its files holds which class. In a docstring, "Explained in:" names the page of [cosmolike-map](https://kailicao.github.io/cosmolike-map/) where the class is explained, with its options, and "Corresponds to:" names the C or C++ definitions whose work a class or function does, by their paths on the same site; "Outside the mapped code, it corresponds to" names code that the site does not map.
