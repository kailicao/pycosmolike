# Development tools

The scripts that check and time the object-oriented classes, for a developer changing them. Unlike `tests/`, which checks the package against its frozen references, these compare two trees of the code, time it, and show where its time goes. The comparisons with CosmoLike's compiled C, and the builds of the C they need, are on the branch `legacy` (its `tools/`).

## What they need

What `tests/` needs (its README, What they need): the challenge's dataset in the build folder (`dc1_real/`), and the CAMB tables of the Fisher paper's maximum-likelihood point (`camb_dc1_real_ml.npz`, from `tests/camb_inputs.py`). They find the build folder as `tests/driver.py` does (`PYCOSMOLIKE_BUILD`, by default `build/` beside the checkouts). Each runs on one thread unless it says otherwise.

## The tools

- `check_main.sh`: every check of a tree, one process at a time: every module imports; the frozen references (`tests/test_references.py`: the vectors, the covariance at low and at full accuracy, and, with `CAMB159` set to a folder holding CAMB 1.5.9, the vectors under `"dc1"`); the guards, the configuration from YAML, and the covariance after `activate()`; with `LEGACY_STATE` set to a snapshot from the `legacy` branch's `tools/state.py`, the global state against the translation's. `bash tools/check_main.sh <out folder> [low]`, from the repository's top folder; `low` leaves out the covariance at full accuracy (about 4 minutes).
- `time_cov.sh`: the covariance's time at full accuracy, compiling left out: for each tree, a Numba cache folder of its own, one run to compile, one timed. `bash tools/time_cov.sh <out folder> <tree> [tree ...]`; the timed runs' archives can then be compared with `cov_compare.py`.
- `profile.sh`: where the real-space vector's time goes: by compiled kernel (`kernel_times.py`), the classes' own Python around the kernels (`python_times.py`), and cProfile's view of both (`profile_steady.py`). `bash tools/profile.sh <out folder> [rounds]`.
- `cov_compare.py`: covariance archives against a reference, part by part (the largest and median relative difference), with the effect on a χ² of 200 draws. `python tools/cov_compare.py <ref.npz> <other.npz> [...]`.
- `npz_same.py`: two archives, array by array, bit for bit.
- `state.py`: a snapshot of CosmoLike's global state after the setup and one point, or the comparison of two snapshots.
- `cov_after_activate.py`: the covariance computed after `activate()` re-set its model up, against the covariance at low accuracy, bit for bit (run by `check_main.sh`).
