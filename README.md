# pycosmolike: CosmoLike in Python

**This repository is under development and contains unvetted AI-generated code. It is not part of CosmoLike, and CosmoLike's developers have not vetted it; please refer to [CosmoLike](https://github.com/CosmoLike) for the code itself.**

pycosmolike is a Python version of [CosmoLike](https://github.com/CosmoLike)'s core, [cocoa-cosmolike-core](https://github.com/CosmoLike/cocoa-cosmolike-core), and of the Roman real-space project, [cocoa_roman_real](https://github.com/CosmoLike/cocoa_roman_real), written by Kaili Cao, a member of the CoCoA team, with AI (Claude), in a structure of its own, drawn on the design page of the code's documentation site, cosmolike-map ([kailicao.github.io/cosmolike-map](https://kailicao.github.io/cosmolike-map/); the design page is `design/overview.html` there). Both are under the MIT License, kept here (`LICENSE`).

## What it is

pycosmolike holds CosmoLike's core as classes, designed on the design page of cosmolike-map, the site that explains every file of the C: the classes of the families (one module or folder per part of the model: The parts, below), their numerics in `pycosmolike/kernels/`, and, in `pycosmolike/_translated/`, the parts of a translation of the C that the classes run, in the C's structure (one module per C or C++ source file, one function per function). The translation was made from cocoa-cosmolike-core at 3ab49b0 (Nov 4, 2026) and cocoa_roman_real at 0559522 (Oct 16, 2026); as a whole, with its tests against the C, it is on the branch `legacy`, which tracks the C version. Use `main` for the package; `legacy` is for comparisons with the C.

## Install

Python 3.13 or later (for `math.fma`), with NumPy, SciPy, Numba, and llvmlite; PyYAML for configurations in YAML (`pip install .[yaml]`), CAMB for the matter power tables (`pip install .[camb]`), matplotlib for the notebooks, and Cobaya for the Cobaya adapter (`pycosmolike/cobaya.py`):

```bash
pip install git+https://github.com/kailicao/pycosmolike    # from GitHub, the branch main
pip install .                                               # or from a clone's folder
```

With the optional groups from GitHub: `pip install "pycosmolike[yaml,camb] @ git+https://github.com/kailicao/pycosmolike"`. The installed package holds the classes and `configs/roman_real.yaml`; the examples, the notebooks, the tests, and the documents are in the repository, so clone it for them (`git clone https://github.com/kailicao/pycosmolike`).

This is version 0.0.1 (`pyproject.toml`).

## One run

A data vector and its χ² from a dataset folder of the Roman data challenge DC1 (the challenge's files are not part of the package; `tests/README.md` says where they come from):

```python
from pycosmolike import Config, Likelihood, Model
from pycosmolike.cosmology.camb_run import likelihood_tables

cfg = Config.from_dataset("build/dc1_real", "dc1.dataset")
model = Model.from_config(cfg)
like = Likelihood.from_config(cfg, model.layout)  # Or Likelihood(data, covariance, model.layout, mask).
model.update(params, likelihood_tables(params))  # the nuisance parameters by name; CAMB's tables
chi2 = like.chi2(model.compute_data_vector(like.mask))
```

`likelihood_tables` (`pycosmolike.cosmology.camb_run`, which needs CAMB) runs CAMB once at the cosmological parameters in `params` (`omegam`, `omegab`, `H0`, `ns`, `As_1e9`), with the challenge's settings and on the Roman likelihood's grids; any other provider's tables in the same form can be passed instead. `examples/roman_datavector.py` runs this from the command line, and `examples/roman_covariance.py` computes the covariance of the challenge's survey (`pycosmolike.forecast.roman_dc1_settings`, `covariance_from_forecast`).

## The parts

The modules, layered by dependency: `config.py` (`Config`, the run's settings by family, from YAML, a dictionary, or a `.dataset` file; `configs/roman_real.yaml`), `survey/` (`Survey`, `Footprint`, `Sample`), `cosmology/` (`Cosmology` with a pluggable `Provider`, `Baryons`, `OneLoop`), `halo/` (`HaloModel`), `layout.py` (`Layout`: probes, angular bins or bands, pairs, blocks), `tracers/` (`Shear`, `GalaxyDensity`), `twopoint/` (`TwoPoint`), `datavector.py` (`DataVector`), `likelihood.py` (`Likelihood`), `covariance/` (`Covariance`), `model.py` (`Model`, one point: `Model.from_config(cfg)`, then `model.update(params, tables)`), and `forecast.py` (`covariance_from_forecast`, a forecast's covariance with its survey built as a `Model`). Each family's `__init__.py` says which of its files holds which class, and `pycosmolike/__init__.py` lists the names imported from the package's top. `pycosmolike/kernels/` holds the classes' numerics, and `pycosmolike/_translated/` the parts of the translation of the C that the classes run, in the C's structure.

## Status, checks, and speed

- `docs/status.md`: what the package covers (DC1's data vectors in real and Fourier space and its covariance, and the paths beyond DC1 that run), what the classes compute and what they wrap, and the known limitations.
- `docs/checks/`: the results of the checks, one file per quantity, each opening with its current result. DC1's data vectors and covariance are identical bit for bit to frozen references (`tests/test_references.py`).
- `docs/speed.md`: on one thread of a cluster node, the real-space vector takes 0.233 s (the C 0.336 s) and the full covariance 209.5 s (the C 279.1 s).
- `docs/versions.md`: the version toggle (`"3ab49b0"`, the default, or `"dc1"`, the June 2025 code of the data challenge), whose one home is `pycosmolike/support/settings.py`.
- `docs/conventions.md`: how the translation and the kernels are written.
- `notebooks/`: tutorials on DC1's inputs, each run from top to bottom with its outputs kept: the real-space data vector against the data, how it follows the cosmology, the nuisance parameters' effects, the model options beyond DC1, Fourier space, and the covariance (`notebooks/README.md`).
- `tests/` and `dev/`: the tests and the development tools (their READMEs).

## Credit

CosmoLike is the work of its developers. Krause & Eifler (2017, [arXiv:1601.05779](https://arxiv.org/abs/1601.05779)) describe its multiprobe framework. The code translated here, cocoa-cosmolike-core and cocoa_roman_real, is developed within CoCoA, with Vivian Miranda as lead developer (by far the most commits in both repositories' git histories), and commits from Jiachuan Xu (the core) and from Haley Bowden and Tim Eifler (the Roman project). The C FAST-PT engine (`cfastpt/`, translated in `_translated/cfastpt/`) implements the FAST-PT method of McEwen et al. (2016, [arXiv:1603.04826](https://arxiv.org/abs/1603.04826)) and its tensor extension by Fang, Blazek, McEwen & Hirata (2017, [arXiv:1609.05978](https://arxiv.org/abs/1609.05978)). The non-Limber projections follow the method and the 2D-FFTLog of Fang, Krause, Eifler & MacCrann (2020a, [arXiv:1911.11947](https://arxiv.org/abs/1911.11947)) and Fang et al. (2020b, [arXiv:2004.04833](https://arxiv.org/abs/2004.04833)). The covariance's assembly (`pycosmolike/covariance/covariance.py`, the class `Covariance`) is adapted from the core's own Python (`cosmolike_notebook_utils.covariance`), not translated from C. None of them has reviewed this translation.
