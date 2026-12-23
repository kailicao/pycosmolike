# pycosmolike: CosmoLike in Python

**This repository is under development and contains unvetted AI-generated code. It is not part of CosmoLike, and CosmoLike's developers have not vetted it; please refer to [CosmoLike](https://github.com/CosmoLike) for the code itself.**

pycosmolike computes CosmoLike's 3×2pt data vectors (cosmic shear, galaxy–galaxy lensing, and galaxy clustering, in real and Fourier space) and their covariances, in Python: for the Roman data challenge DC1, checked against CosmoLike's compiled C ([`docs/checks/`](docs/checks/), each file opening with its current result) and held bit for bit to frozen references of its own results, and beyond it (other alignment and bias models, a covariance at any point, Fisher forecasts, a likelihood in Cobaya).

It is a Python version of [CosmoLike](https://github.com/CosmoLike)'s core, [cocoa-cosmolike-core](https://github.com/CosmoLike/cocoa-cosmolike-core), and of the Roman real-space project, [cocoa_roman_real](https://github.com/CosmoLike/cocoa_roman_real), written by Kaili Cao, a member of the CoCoA team, with AI (Claude). Its structure is its own, drawn on the design page of cosmolike-map ([kailicao.github.io/cosmolike-map](https://kailicao.github.io/cosmolike-map/), `design/overview.html` there), the site that explains every file of the C. The C code and this Python version are under the MIT License; one file, [`LICENSE`](LICENSE), carries both copyrights.

## What it is

The model is a set of classes, one module or folder per part (the survey, the cosmology, the halo model, the tracers, the two-point functions, the likelihood, the covariance: The parts, below), with their numerics in [`pycosmolike/kernels/`](pycosmolike/kernels/) and, in [`pycosmolike/_translated/`](pycosmolike/_translated/), the parts of a translation of the C that the classes still run, in the C's structure (one module per C or C++ source file, one function per function). The translation was made from cocoa-cosmolike-core at 3ab49b0 (Nov 4, 2026) and cocoa_roman_real at 0559522 (Oct 16, 2026).

**Which branch.** Use `main`, the package. The branch `legacy` holds the whole line-by-line translation of the C, with its tests against the C; it is for comparisons with the C, and it follows the C's versions.

## Install

Python 3.13 or later (for `math.fma`), with NumPy, SciPy, Numba, and llvmlite. The optional groups, by use:

| Group | Installs | For |
|---|---|---|
| `yaml` | PyYAML | configurations in YAML, `Config.roman_real` included |
| `camb` | CAMB | the matter power tables (`likelihood_tables`, a forecast's own CAMB run) |
| `forecast` | PyYAML, CAMB | a covariance and a Fisher forecast from the package alone (the README's runs) |
| `cobaya` | Cobaya, PyYAML, CAMB | the Cobaya adapter ([`pycosmolike/cobaya.py`](pycosmolike/cobaya.py)) |
| `notebooks` | matplotlib, PyYAML, CAMB | the tutorials of [`notebooks/`](notebooks/) |
| `all` | all of these | |

```bash
pip install git+https://github.com/kailicao/pycosmolike    # from GitHub, the branch main
pip install .                                               # or from a clone's folder
```

With an optional group from GitHub: `pip install "pycosmolike[forecast] @ git+https://github.com/kailicao/pycosmolike"`. The installed package holds the classes and [`configs/roman_real.yaml`](pycosmolike/configs/roman_real.yaml); the examples, the notebooks, the tests, and the documents are in the repository, so clone it for them (`git clone https://github.com/kailicao/pycosmolike`).

This is version 0.0.1 ([`pyproject.toml`](pyproject.toml)).

## One run

A data vector and its χ² from a dataset folder of the Roman data challenge DC1 (`dc1_real/` below: a `.dataset` file, CoCoA's text file of `key = value` lines that names a dataset's inputs, and the files it names, the n(z), the data vector, the covariance, and the mask; the challenge's files are not part of the package, and [`tests/README.md`](tests/README.md) says where they come from):

```python
import json
import os

from pycosmolike import Config, Likelihood, Model
from pycosmolike.cosmology.camb_run import likelihood_tables  # the group camb

data = os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real")  # the challenge's files: below
params = json.load(open("tests/params/dc1_real_ml.json"))  # a point: below
cfg = Config.from_dataset(data, "dc1.dataset")
model = Model.from_config(cfg)
like = Likelihood.from_config(cfg, model.layout)  # Or Likelihood(data, covariance, model.layout, mask).
model.update(params, likelihood_tables(params))  # the matter power tables from CAMB
chi2 = like.chi2(model.compute_data_vector(like.mask))  # 1.8208; rows off the mask are not computed (zeros).
```

Run from a clone's folder, with the group `camb` installed. The variable `PYCOSMOLIKE_DATA` names the folder that holds the challenge's files, `dc1_real/` among them, made by the few commands of [`tests/README.md`](tests/README.md) (The data for the README's examples). `params`, here DC1's maximum-likelihood point from the Fisher paper (Cao et al. 2026, arXiv:2601.00438), is a dictionary:

| Name | Parameter | Where it is left out |
|---|---|---|
| `omegam`, `omegab`, `H0`, `ns`, `As_1e9` | the cosmology: all matter (massive neutrinos included), baryons, H0, the spectral index, and 10⁹ A_s | needed |
| `mnu`, `tau` | the neutrinos' mass in eV, and the optical depth | the challenge's (0.06 for `mnu`) |
| `roman_DZ_S1` to `roman_DZ_S8` | the source photo-z shifts; the lens shifts equal them, as in the challenge | 0 |
| `roman_M1` to `roman_M8` | the shear calibrations | 0 |
| `roman_A1_1`, `roman_A1_2` | the NLA alignments' amplitude, and their redshift slope η | 0 |
| `roman_B1_1` to `roman_B1_8` | the linear biases | 1 |

The prefix `roman_` is the configuration's (`tracers.param_prefix` in [`configs/roman_real.yaml`](pycosmolike/configs/roman_real.yaml)). [`tests/params/dc1_real_ml.json`](tests/params/dc1_real_ml.json) is the challenge's maximum-likelihood point in this form. `likelihood_tables` (`pycosmolike.cosmology.camb_run`, which needs CAMB) runs CAMB once at the cosmological parameters, with the challenge's settings and on the Roman likelihood's grids; any other provider's tables in the same form can be passed instead. [`examples/roman_datavector.py`](examples/roman_datavector.py) runs this from the command line, with the matter tables saved by [`tests/camb_inputs.py`](tests/camb_inputs.py) in place of `likelihood_tables` (`python examples/roman_datavector.py dc1_real dc1.dataset tests/params/dc1_real_ml.json camb_dc1_real_ml.npz dv.npy`; [`tests/README.md`](tests/README.md) gives the command that writes the NPZ), and [`examples/roman_covariance.py`](examples/roman_covariance.py) computes the covariance of the challenge's survey (`pycosmolike.forecast.roman_dc1_settings`, `covariance_from_forecast`).

In Cobaya, the likelihood is `pycosmolike.cobaya.CosmolikeLikelihood`, with the configuration (a pycosmolike YAML file or a `.dataset` file) and the nuisance parameters as its input parameters; CAMB comes from the run's theory block, and the `params` block declares the cosmological parameters as in the challenge's `EXAMPLE_MCMC.yaml` (in `data_challenge1_real_medium/` of its repository, `CosmoLike/roman_cpip_data_challenge` on GitHub; an excerpt):

```yaml
likelihood:
  pycosmolike:
    class: pycosmolike.cobaya.CosmolikeLikelihood
    config: dc1_real/dc1.dataset
    input_params: [roman_DZ_S1, roman_M1, roman_A1_1, roman_B1_1]   # four of the 26: list every one sampled or fixed
theory:
  camb:
    extra_args: {halofit_version: takahashi, k_per_logint: 20}   # the challenge's other settings: tests/cobaya_point.py
```

The adapter's options (the covariance at each point, the baryonic principal components, the one-loop tables from Python's FAST-PT, and `ggl_exclude`, the lens-source pairs left out, which a Fourier `.dataset` of the challenge takes as [[7, 0], [7, 1]], as its Fourier `EXAMPLE_MCMC.yaml` gives them) are listed in its docstring ([`pycosmolike/cobaya.py`](pycosmolike/cobaya.py)), and [`tests/cobaya_point.py`](tests/cobaya_point.py) runs it at DC1's maximum-likelihood point.

A `.dataset` file in Fourier space takes the band centers (`layout.fourier_bands`), as the Fourier challenge's data were made, and the layout's other defaults, among them `ggl_exclude` (the lens and source bins' pairs of galaxy-galaxy lensing left out, counted from 0) [[6, 0], [7, 0], [7, 1]], while the challenge's data exclude [[7, 0], [7, 1]] (a `.dataset` does not hold the pairs left out, which differ between datasets). A run on them gives a pycosmolike YAML, a copy of [`configs/roman_real.yaml`](pycosmolike/configs/roman_real.yaml) with `space: fourier`, `n_cl: 15`, `l_min: 30`, `l_max: 4000`, `l_max_shear: 4000`, `fourier_bands: centers`, and that `ggl_exclude` in its layout, and the Fourier dataset's files ([`docs/checks/fourier-space.md`](docs/checks/fourier-space.md)).

The covariance can also follow the data vector's model, at any point:

```python
from pycosmolike import covariance_from_model, covariance_at

from pycosmolike.forecast import format_differences

# The model's n(z), photo-z shifts, biases, alignments, and calibration, with DC1's survey (another:
# survey=dict(pycosmolike.forecast.DC1_SURVEY, area_deg2=1000.0)). low=True is a coarse accuracy, some 20 s, to try a
# script: In the forecast below, it makes the error of omegam 14% too small. For results, leave it out (minutes), or use
# low="middle", with every error within 0.3% at a quarter of the time.
# The choice "neutrinos" is needed because mnu is 0.06 eV unless `params` gives it.
cov = covariance_from_model(model, params, low=True, choices={"neutrinos": "cb"})
parts = cov.compute()                        # "gaussian", "ssc" (super-sample), "cng" (connected), "total", ...
print(format_differences(cov.differences))   # model_differences: what follows the vector's model, and what not
other = dict(params, roman_DZ_S1=0.003)
parts2 = covariance_at(cov, other).compute()   # `cov` itself moved to another point; `parts` stays as it was
model.activate()                             # before the data vector's model is used again: one model at a time
```

This is not the challenge's own covariance file, `cov_dc1`, which another code made at another cosmology, with other biases: The variances differ, by up to a factor of 2 for most entries ([`docs/checks/covariance.md`](docs/checks/covariance.md)), and so do a forecast's errors. `fisher.read_covariance` reads the file.

Every choice, with its values and its effect, is in [`docs/covariance-options.md`](docs/covariance-options.md).

`pycosmolike.fisher` computes Fisher forecasts from these pieces: derivatives by a five-point stencil, a regression, or a 17-point fit, with a step search; the Fisher matrix with the covariance's trace term as an option; σ8 in place of A_s; the figures of merit of Cao et al. (2026, [arXiv:2601.00438](https://arxiv.org/abs/2601.00438)), with a covariance from a file as a fixed input ([`tests/fisher_table1.py`](tests/fisher_table1.py) reproduces the paper's Table 1 as today's code computes it).

A forecast in three parameters, the others fixed, with the covariance above:

```python
import numpy as np

from pycosmolike import fisher

vector = fisher.DataVectorFunction(model, likelihood_tables)
steps = {"omegam": 0.005, "As_1e9": 0.05, "roman_B1_1": 0.005}
derivatives = {name: fisher.derivative(vector, params, name, step) for name, step in steps.items()}
keep = np.asarray(like.mask).astype(bool)
F, names = fisher.fisher_matrix(derivatives, parts["total"], keep=keep)
print(fisher.figures_of_merit(F, names, first="As_1e9")["errors"])  # 0.00095, 0.0212, and 0.0070, at low=True

# sigma8 in place of A_s, from its own derivatives.
ds8 = {name: fisher.derivative(lambda q: np.array(likelihood_tables(q)["sigma8"]), params, name, steps[name])
       for name in ("omegam", "As_1e9")}
F8, names8 = fisher.fisher_matrix(fisher.to_sigma8(derivatives, ds8), parts["total"], keep=keep)
print(fisher.figures_of_merit(F8, names8)["errors"])

# The chi^2 away from the point, to second order (DALI), where the Fisher matrix is not enough. The second derivatives
# take wider steps; the offsets are in the order of `derivatives`: here, ten errors of omegam.
second = fisher.second_derivatives(vector, params, {"omegam": 0.01, "As_1e9": 0.1, "roman_B1_1": 0.02})
print(fisher.dali_chi2([0.01, 0.0, 0.0], derivatives, second, parts["total"], keep=keep))  # 1987
# The model is now where the last derivative left it: model.update(params, ...) before it is used again.
```

For every parameter, a plan of steps found for DC1: `plan = json.load(open("tests/params/fisher_dc1_real.json"))`, then `fisher.planned_derivatives(vector, params, plan["ref_scale"], fisher.forecast_steps(plan), regression=("H0", "omegab", "omegam"))`. The file holds exponents s, for steps ref_scale/2^s, not steps.

A fit to a measured vector, here the model's own with noise, in the same three parameters:

```python
# Two settings make the vector smooth in the parameters, which a fit needs (docs/checks/fisher.md).
cfg = Config.from_dataset(data, "dc1.dataset", accuracy={"nonlimber_tolerance": 0, "source_edge": 3.99})
model = Model.from_config(cfg)
vector = fisher.DataVectorFunction(model, likelihood_tables)
measured = vector(params)
noise = np.random.default_rng(1).normal(size=keep.sum())
measured[keep] += np.linalg.cholesky(parts["total"][np.ix_(keep, keep)]) @ noise
# Steps of about a tenth of each error; Gaussian priors, where there are any: priors={"roman_DZ_S1": (0.0, 0.003)}.
fit = fisher.best_fit(vector, params, {"omegam": 1e-4, "As_1e9": 2e-3, "roman_B1_1": 7e-4}, measured, parts["total"],
                      keep=keep)
print(fit["converged"], fit["chi2"], {name: fit["params"][name] for name in fit["error"]}, fit["error"])
```

Beyond one run:

- **A covariance that follows the point** enters a likelihood through `VaryingCovarianceLikelihood` ([`likelihood.py`](pycosmolike/likelihood.py): χ² + ln det C, both from one Cholesky factor, with the smallest eigenvalue of each point's correlation matrix recorded), and in Cobaya through the adapter's option `covariance: model`.
- **Realizations:** `pycosmolike.realizations` draws Gaussian realizations of the data vector, from the total covariance or from its parts (the super-sample part through the factors `ssc_shell` and `ssc_weight` that `Covariance.compute` returns, one long mode per radial shell), and forms sample covariances with the Hartlap factor of their inverse.
- **A design of points:** `pycosmolike.design` runs the data vector (and, optionally, the covariance) over a design of points, such as a Latin hypercube, one archive per point, so that a cut run resumes and processes share the points.
- **Baryonic feedback** enters through the tables, as a provider (`pycosmolike.cosmology.FeedbackProvider`), so that the data vector and the covariance read the same suppressed power: CosmoLike's scenarios (read from a checkout of the core), a table of one's own, or CAMB's HMcode-2020 feedback; the principal components of a suite of such scenarios become templates (`principal_components`).
- **Gravity and growth beyond w0 and wa** enter through the tables too (`pycosmolike.cosmology.GravityProvider`), for the data vector, CMB lensing, and the covariance alike (`model.update(p, GravityProvider(likelihood_tables(p), p))`, with `mu0`, `sigma0`, ... in `p`; without the provider, such a point is refused): μ and Σ that grow with dark energy or stay constant, a growth index, a background for the growth apart from the distances', or Hu & Sawicki's f(R); in Cobaya, the adapter's option `gravity` ([`tests/gravity.py`](tests/gravity.py)). No screening: The smallest scales are to be cut.
- **The covariance's survey and matter:** A footprint other than a spherical cap enters through its angular power (the settings' `mask_cl`), and massive neutrinos through the option `neutrinos: "cb"`, the cold matter's halo model in the non-Gaussian parts ([`docs/checks/covariance.md`](docs/checks/covariance.md)).
- **Mocks:** `pycosmolike.mocks` draws mock data vectors whose low multipoles (ℓ ≤ 300) are measured spectra, the sample covariance of the fields' Gaussian modes (Wishart statistics, so the entries are skewed where few modes count), with the rest of the Gaussian part and the super-sample mode drawn as Gaussians: Their covariance is the Gaussian and super-sample parts ([`tests/mocks.py`](tests/mocks.py)).
- **The covariance with the HOD, a prototype:** `covariance_from_model(..., choices={"galaxies": "model"})` gives a model with an HOD (`tracers.include_HOD_GX: 1`) its HOD in the covariance: The Gaussian part's galaxy spectra are the HOD's, and the super-sample and connected parts take the HOD's large-scale bias, the connected part with the HOD's own one-halo term under `hod_connected="one_halo"` ([`tests/cov_hod.py`](tests/cov_hod.py)). The covariance is positive definite with an HOD whose density matches the survey's: [`tests/params/hod_dc1_density.json`](tests/params/hod_dc1_density.json) is fitted to DC1's lens densities, and `lens_noise="hod"` takes each lens bin's noise from the HOD's own density ([`docs/checks/covariance.md`](docs/checks/covariance.md)).
- **Exact derivatives, a prototype:** `pycosmolike.autodiff` restates the Limber spectra of the three probes (linear bias, without alignments, magnification, or RSD) in forward-mode dual numbers, so that one evaluation gives the spectra and their exact derivatives in the sources' and lenses' photo-z shifts and the linear biases, with no step to choose (within 2.4e-4 of the package's five-point derivatives for shear, 1.8e-3 for the lens spectra; [`tests/autodiff.py`](tests/autodiff.py)).
- **Systematics templates:** `pycosmolike.templates` adds additive or multiplicative templates to the data vector, with their amplitudes sampled or marginalized analytically under Gaussian priors.
- **CMB lensing and templates in a likelihood:** `pycosmolike.joint.JointLikelihood` holds the 3x2pt data, CMB lensing's band powers after them, their joint covariance (`covariance.cmb.joint_covariance`), and templates; `save` writes one file, which the Cobaya adapter reads as `joint_file` ([`tests/joint_likelihood.py`](tests/joint_likelihood.py)).
- **CMB lensing, a prototype:** `pycosmolike.cmb_lensing` computes the CMB convergence's Limber spectra with the data vector's tracers (κκ, gκ, sκ; κκ within 1% of CAMB's), and their band powers; `pycosmolike.covariance.cmb.joint_covariance` gives the covariance of the 3x2pt vector followed by them, all three parts, for a reconstruction noise given; `pycosmolike.joint` puts them in a likelihood.
- **Several models in one process:** One `Model` owns CosmoLike's global structures at a time, and `model.activate()` sets an earlier model up again; with `pycosmolike.support.state.set_mode("swap")`, each model keeps its own copy of them, and switching costs milliseconds ([`docs/status.md`](docs/status.md)).
- **The June 2025 code:** [`docs/versions.md`](docs/versions.md) gives the version toggle (`"dc1"`) and the option `accuracy.source_edge`, which reproduces the 2025 code's derivative in the largest photo-z shift.

## The parts

The modules, layered by dependency:

- [`config.py`](pycosmolike/config.py): `Config`, the run's settings by family, from YAML, a dictionary, or a `.dataset` file ([`configs/roman_real.yaml`](pycosmolike/configs/roman_real.yaml));
- [`survey/`](pycosmolike/survey/): `Survey`, `Footprint`, `Sample`;
- [`cosmology/`](pycosmolike/cosmology/): `Cosmology` with a pluggable `Provider`, `Baryons`, `OneLoop`, `FeedbackProvider`;
- [`halo/`](pycosmolike/halo/): `HaloModel`;
- [`layout.py`](pycosmolike/layout.py): `Layout` (probes, angular bins or bands, pairs, and blocks);
- [`tracers/`](pycosmolike/tracers/): `Shear`, `GalaxyDensity`;
- [`twopoint/`](pycosmolike/twopoint/): `TwoPoint`;
- [`datavector.py`](pycosmolike/datavector.py): `DataVector`;
- [`likelihood.py`](pycosmolike/likelihood.py): `Likelihood`; `VaryingCovarianceLikelihood`, a covariance that follows the point;
- [`covariance/`](pycosmolike/covariance/): `Covariance`;
- [`model.py`](pycosmolike/model.py): `Model`, one point (`Model.from_config(cfg)`, then `model.update(params, tables)`);
- [`forecast.py`](pycosmolike/forecast.py): `covariance_from_forecast`, a forecast's covariance with its survey built as a `Model`; `covariance_from_model` and `covariance_at`, the covariance of a data vector's model at any point;
- [`fisher.py`](pycosmolike/fisher.py): Fisher forecasts;
- [`realizations.py`](pycosmolike/realizations.py): Gaussian draws of the data vector;
- [`mocks.py`](pycosmolike/mocks.py): mock data vectors from measured spectra;
- [`autodiff.py`](pycosmolike/autodiff.py): exact derivatives by dual numbers (a prototype);
- [`design.py`](pycosmolike/design.py): a design of points;
- [`templates.py`](pycosmolike/templates.py): systematics templates;
- [`cmb_lensing.py`](pycosmolike/cmb_lensing.py): the CMB lensing spectra (a prototype), with their covariance in [`covariance/cmb.py`](pycosmolike/covariance/cmb.py);
- [`flexion.py`](pycosmolike/flexion.py): the flexion's spectra and their signal-to-noise ratio (a prototype);
- [`cobaya.py`](pycosmolike/cobaya.py): the Cobaya adapter.

Each family's [`__init__.py`](pycosmolike/__init__.py) says which of its files holds which class, and [`pycosmolike/__init__.py`](pycosmolike/__init__.py) lists the names imported from the package's top. [`pycosmolike/kernels/`](pycosmolike/kernels/) holds the classes' numerics, and [`pycosmolike/_translated/`](pycosmolike/_translated/) the parts of the translation of the C that the classes run, in the C's structure.

## Status, checks, and speed

- [`docs/status.md`](docs/status.md): what the package covers and how far each part is checked, which option to take for which use, and the known limitations; [`docs/changelog.md`](docs/changelog.md): the dated development notes.
- [`docs/checks/`](docs/checks/): the results of the checks against the C, one file per quantity, each opening with its current result. The package's own results on DC1 are held bit for bit to frozen references ([`tests/test_references.py`](tests/test_references.py)), so that a change that moves them shows.
- [`docs/speed.md`](docs/speed.md): on one thread of a cluster node, the real-space vector takes 0.176 s (Dec 17, 2026; the C 0.336 s) and the full covariance 209.5 s (the C 279.1 s).
- [`docs/versions.md`](docs/versions.md): the version toggle (`"3ab49b0"`, the default, or `"dc1"`, the June 2025 code of the data challenge), whose one home is [`pycosmolike/support/settings.py`](pycosmolike/support/settings.py).
- [`docs/conventions.md`](docs/conventions.md): how the translation and the kernels are written.
- [`notebooks/`](notebooks/): tutorials on DC1's inputs, each run from top to bottom with its outputs kept: the real-space data vector against the data, how it follows the cosmology, the nuisance parameters' effects, the model options beyond DC1, Fourier space, and the covariance ([`notebooks/README.md`](notebooks/README.md)).
- [`tests/`](tests/) and [`dev/`](dev/): the tests and the development tools (their READMEs).

## How to cite

[`CITATION.cff`](CITATION.cff) gives the package's citation; please cite CosmoLike (Krause & Eifler 2017) and the papers under Credit, below, with it.

## Credit

CosmoLike is the work of its developers. Krause & Eifler (2017, [arXiv:1601.05779](https://arxiv.org/abs/1601.05779)) describe its multiprobe framework. The code translated here, cocoa-cosmolike-core and cocoa_roman_real, is developed within CoCoA, with Vivian Miranda as lead developer, and commits from Jiachuan Xu (the core) and from Haley Bowden and Tim Eifler (the Roman project). The C FAST-PT engine (`cfastpt/`, translated in [`_translated/cfastpt/`](pycosmolike/_translated/cfastpt/)) implements the FAST-PT method of McEwen et al. (2016, [arXiv:1603.04826](https://arxiv.org/abs/1603.04826)) and its tensor extension by Fang, Blazek, McEwen & Hirata (2017, [arXiv:1609.05978](https://arxiv.org/abs/1609.05978)). The non-Limber projections follow the method and the 2D-FFTLog of Fang, Krause, Eifler & MacCrann (2020a, [arXiv:1911.11947](https://arxiv.org/abs/1911.11947)) and Fang et al. (2020b, [arXiv:2004.04833](https://arxiv.org/abs/2004.04833)). The covariance's assembly ([`pycosmolike/covariance/covariance.py`](pycosmolike/covariance/covariance.py), the class `Covariance`) is adapted from the core's own Python (`cosmolike_notebook_utils.covariance`), not translated from C. None of them has reviewed this translation.
