# Development tools

The scripts that check and time the translation, compare it with CosmoLike's compiled C, and build that C, for a developer changing the code. Unlike `tests/`, which runs the translation and the C through the same calls, these compare two trees of the translation, time it, show where its time goes, and measure the C's own spread across compilers.

## What they need

What `tests/` needs (its README, What they need): the checkouts, the build folder with the challenge's dataset (`dc1_real/`) and the CAMB tables of the Fisher paper's maximum-likelihood point (`camb_dc1_real_ml.npz`, from `tests/camb_inputs.py`), and, for the comparisons with the C, its builds (`c-builds/`, below). They find the folders as `tests/driver.py` does (`PYCOSMOLIKE_CHECKOUTS`, `PYCOSMOLIKE_BUILD`). Each runs on one thread unless it says otherwise.

## The tools

- `check_legacy.sh`: every check of a tree, one process at a time: every module imports; the translation's real-space vector (and the C's beside it, if `c-default` is built; the C module, as built here, ends its process with a segmentation fault, exit code 139, after the vector is saved: At exit, its static objects free NumPy memory after Python has finalized (a gdb trace), so the script reports that code and does not count it as a problem), the Fourier project's vector, and the covariance at low accuracy and, unless `low`, at full accuracy on one and four threads, written into the out folder and compared bit for bit with a reference folder if one is given (this script's out folder from another tree, such as the tree before a change). Last, the full kernel test (`tests/test_kernels.py`) on one and four threads. `bash tools/check_legacy.sh <out folder> [reference folder] [low]`, from the repository's top folder.
- `time_cov.sh`: the covariance's time at full accuracy, compiling left out: for each tree, a Numba cache folder of its own, one run to compile, one timed (the whole run by the clock). `bash tools/time_cov.sh <out folder> <tree> [tree ...]`.
- `profile.sh`: where the real-space vector's time goes: by compiled kernel (`kernel_times.py`) and cProfile's view of the Python around them (`profile_legacy.py`). `bash tools/profile.sh <out folder> [rounds]`.
- `cov_times.py`, `cov_spectra_times.py`: where the covariance's time goes: the inclusive times and calls of chosen functions, up to the n-th call of one; the same for the Gaussian spectra, the first stage. Run from `tests/`; their docstrings give the commands.
- `cov_capture.py`: the arguments of one kernel call inside a covariance run, saved, for trials of that kernel on the run's own arrays.
- `plain_check.py`: the real-space vector with the plain loops in place of the compiled kernels, at LMAX = 3000, against the kernels' vector or another tree's, bit for bit.
- `trace_calls.py`: every function of the package the real-space vector calls, by phase, with counts.
- `dchi2.py`: Δχ² between two real-space vectors under DC1's covariance, with the largest difference in error bars and the largest relative difference, per block.
- `cov_compare.py`, `npz_same.py`, `state.py`: covariance archives against a reference (part by part, and the effect on a χ²); two archives bit for bit; CosmoLike's global state after the setup and one point, or two snapshots compared (a snapshot from here can be compared with one from the `main` branch's `dev/state.py`).
- `cov_spread.py`, `cov_chi2.py`: covariance archives against a reference in the form of the tables of `tests/results.md` (per part and probe, the largest fractional difference on the diagonal, and over the whole matrix the largest difference relative to √(C_ii C_jj)), and the effect of the difference on a χ² over 1,000 draws.
- `cc_vec.py`, `compiler_compare.py`: the C's spread across compilers and flags: one build's real-space vector, then every build's vectors (real space, and Fourier space from `tests/fourier_dv.py`) and covariance (`tests/cov_run.py`) against the reference build's, by Δχ², error bars, and relative differences.
- `c-builds/`: the builds of the C (its README).
