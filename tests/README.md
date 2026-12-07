# The tests of `main`

These scripts run the object-oriented classes on the inputs of the Roman data challenge (DC1) and check them against frozen references: `main`'s own results, bit for bit, and the results of the tree that the branches `main` and `legacy` were split from (Dec 3, 2026), where the classes and the translation gave the same bits, within a tolerance (`test_references.py`). The differential tests against CoCoA's compiled C, and the translation's own tests, are on the branch `legacy` (its `tests/`); the results of all of them up to the split are in `results.md`.

## What they need

The C builds, the checkouts they compile, and the challenge's data are not part of this repository. The scripts that build the C, and the comparisons with it, are on the branch `legacy` (its `tools/`); this branch's `tools/` holds the scripts that check and time the classes (its README). `driver.py` finds the inputs through two environment variables:

- `PYCOSMOLIKE_CHECKOUTS`: the folder that holds read-only checkouts of `cocoa-cosmolike-core` and `cocoa_roman_real` (at the commits in the repository's README). By default, the folder that holds this repository.
- `PYCOSMOLIKE_BUILD`: the build folder. By default, `build/` in the checkouts' folder. It holds:
  - The C builds, one folder per variant (`c-default`, `c-nofma`, `c-O0`, `c-fastmath`; the flags are in `results.md`), each with the compiled module `cosmolike_roman_real_interface`. They compile the same sources and defines as `cocoa_roman_real/interface/MakefileCosmolike`, out of tree, from the two checkouts, with GCC 13.3, pybind11 2.13.6, and Armadillo 12.6, against SIMDe at 24fa542 (Nov 11, 2026) and carma 0.8.0 (507bdf7, Sep 28, 2026), both cloned for the builds. CoCoA's installation scripts (at 1b1bfc3b, Nov 4, 2026) pin carma v0.7.0 and SIMDe 71fd833 instead; the builds were not repeated at those pins.
  - CAMB and, for the covariance, getdist, installed into `pylib/` (`pip install --target <build>/pylib --no-deps camb getdist`); then `PYTHONPATH=<build>/pylib`, and `MPLCONFIGDIR` set to a writable folder.
  - The challenge, cloned into `roman_cpip_data_challenge/`, its Git LFS covariances fetched into `challenge_lfs/`, and a dataset folder (`dc1_real/`) of links to its files. The Fisher paper's code (`cpip-fisher-2025/`) gives the parameter points and its own model vectors.
  - For `fourier_project.py`, the Roman Fourier project, cloned into `cocoa_roman_fourier/` and built into `fourier/c-<variant>/`, with a dataset folder `fourier/dc1_fourier/`.
  - The CAMB inputs that `test_references.py` reads, made once from the checkouts' folder (the repository in `pycosmolike/`, the build folder in `build/`): `camb_dc1_real_ml.npz` and `fourier/camb_ml_zref2.npz` (`vectors`), `camb_dc1_fourier_ml.npz` (`vectors`; the Fourier project's CAMB at `pk_z_refinement` 1), and `out/toggle/camb_dc1_real_ml_dc1.npz` and `out/toggle/camb_dc1_fourier_ml_dc1.npz` (`vectors-dc1`, with CAMB 1.5.9 installed apart: `pip install --target <build>/trace/pylib159 --no-deps camb==1.5.9`):

    ```bash
    PYTHONPATH=build/pylib python pycosmolike/tests/camb_inputs.py pycosmolike/tests/params/dc1_real_ml.json build/camb_dc1_real_ml.npz 5.0
    PYTHONPATH=build/pylib python pycosmolike/tests/fourier_project.py camb pycosmolike/tests/params/dc1_fourier_ml.json build/fourier/camb_ml_zref2.npz 20 2
    PYTHONPATH=build/pylib python pycosmolike/tests/fourier_project.py camb pycosmolike/tests/params/dc1_fourier_ml.json build/camb_dc1_fourier_ml.npz 20 1
    PYCOSMOLIKE_VERSION=dc1 PYTHONPATH=build/trace/pylib159 python pycosmolike/tests/camb_inputs.py pycosmolike/tests/params/dc1_real_ml.json build/out/toggle/camb_dc1_real_ml_dc1.npz 5.0 real
    PYCOSMOLIKE_VERSION=dc1 PYTHONPATH=build/trace/pylib159 python pycosmolike/tests/camb_inputs.py pycosmolike/tests/params/dc1_fourier_ml.json build/out/toggle/camb_dc1_fourier_ml_dc1.npz 20.0 fourier
    ```

## How to run them

From this folder, with the inputs above (one process for each line; `PYCOSMOLIKE_VERSION=dc1` needs CAMB 1.5.9 on `PYTHONPATH`):

```bash
python test_references.py vectors                            # real space at two points, Fourier space 0 0 and 1 1
PYCOSMOLIKE_VERSION=dc1 python test_references.py vectors-dc1  # the same under "dc1"
COV_LOW=1 python test_references.py covariance               # the covariance at low accuracy
python test_references.py covariance                         # at full accuracy (about 4 minutes on one thread)
python oo_guards.py ..; python oo_config.py ..                # the guards; the configuration from YAML
```

Each prints one line per check and ends with `ALL IDENTICAL` or `PASS`, or exits with status 1.

## Files

- `test_references.py`, `references/`: the frozen references: DC1's data vectors (NPY: real space at the Fisher paper's maximum-likelihood point and at a second point with the nuisance parameters moved, Fourier space with non-Limber and with Limber gs and gg, and the same under `"dc1"`) and the covariance at low and full accuracy, kept as the SHA-256 of each array's bytes (`covariance.json`; an archive is 143 MB), compared bit for bit. `references/translation/` holds the split tree's, against which the vectors are also compared within the tolerance (Δχ² at most 1e-18 under DC1's covariance, and at most 1e-9 of an error bar); `REFREEZE=1` writes `main`'s references anew after a change meant to move the numbers.
- `driver.py`, `cov_run.py`, `fourier_project.py`, `camb_inputs.py`: the helpers the tests share (the build folder and the dataset reader; the covariance's settings for DC1; the Fourier project's inputs; CAMB with the challenge's settings). Their paths through the translation's interface are the `legacy` branch's; on `main` they stop at a function `main` does not keep.
- `oo_bench.py`, `oo_bench_fourier.py`: the object-oriented package's benchmark: the DC1 real-space vector at the ML point (and at a second point, nuisance parameters moved, in the same process), or the Fourier project's vector, from the new classes (`model`), compared bit for bit with a reference (the comparisons with the translation were run on the tree the branches were split from, `results.md`, Dec 3, 2026, and the `legacy` mode needs that tree), with chi^2 and the times (setup, first vector, the median of vectors each recomputing every cosmology cache); `BENCH_CAMB` gives other CAMB inputs (such as `"dc1"`'s).
- `oo_cov.py`: the covariance from `Covariance`, or from `covariance_from_forecast` with `COV_MODEL=1`, against a reference archive.
- `oo_cobaya.py`: the Cobaya adapter (`pycosmolike/cobaya.py`) evaluated at a point, with the tables from Cobaya's CAMB (`camb`) or from a theory component (Cobaya is an optional dependency).
- `oo_guards.py`, `oo_cache_paths.py`, `oo_config.py`: the guards (a second `Model` in the process makes the first raise until `activate()`, bit for bit after it; a change of `cosmolike_version` after the setup raises; the likelihood made from arrays equals the files'); the cache paths the benchmark does not cover (a cosmology-only step, a lenses-only step, a change below CosmoLike's tolerance, a sources-only step), the new classes against a fresh `Model` (and, in the `legacy` mode, which needs the tree the branches were split from, against the translation), one process per mode, then `compare`; `Config.roman_real` against `Config.from_dataset` on DC1 (the same settings and vector; skipped without PyYAML).
- `params/`: the parameter points (`dc1_*_ml.json`, the Fisher paper's maximum-likelihood points; `dc1_*_assumed_truth.json`, round values near them, since the challenge does not publish its truth; `example1_frozen.json`, the Roman project's frozen test point).
- `results.md`: the results of the tests up to the split, the translation's included.
