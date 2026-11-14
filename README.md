# pycosmolike: CosmoLike in Python

**This repository is under development and contains unvetted AI-generated code. It is not part of CosmoLike, and CosmoLike's developers have not vetted it; please refer to [CosmoLike](https://github.com/CosmoLike) for the code itself.**

pycosmolike is a Python version of [CosmoLike](https://github.com/CosmoLike)'s core, [cocoa-cosmolike-core](https://github.com/CosmoLike/cocoa-cosmolike-core), and of the Roman real-space project, [cocoa_roman_real](https://github.com/CosmoLike/cocoa_roman_real), written by Kaili Cao, a member of the CoCoA team, with AI (Claude), as a step toward a Python version with a new structure (the design page of the documentation site, cosmolike-map). Both are under the MIT License, kept here (`LICENSE`).

## What it is

`pycosmolike/legacy/` is a translation that keeps CosmoLike's current structure: one Python module per C or C++ source file (`legacy/cosmolike/cosmo2D.py` for `cosmolike/cosmo2D.c`, with what `cosmolike/cosmo2D.h` declares) and one function per function, made from cocoa-cosmolike-core at 3ab49b0 (Nov 4, 2026) and cocoa_roman_real at 0559522 (Oct 16, 2026). Each module is shown, function by function, beside its original on the documentation site of the code, which explains every file. The new, object-oriented package is designed on that site's design page; it is not written yet.

## Status

Every C and C++ source file of the two repositories at those commits is translated (Nov 13, 2026): 56 source files (with their headers) and one header with no source file of its own, in 57 modules (about 93,000 lines with the rest), plus four data modules generated from the C's tables by the scripts in `scripts/`, and the six modules for outside libraries (`gsl.py`, written from the published algorithms its docstring cites; `fftw.py`, `simde.py`, `omp.py`, `hdf5.py`, `log.py`; each says where it cannot match the library exactly). Every module compiles, passes ruff, and imports, except `legacy/cosmolike/tinker_emulator.py`, which keeps calls to functions CosmoLike no longer has, as its C (excluded from the builds) does; `scripts/check_calls.py` finds no call whose arguments or unpacking disagree with its callee. Differential tests (Nov 13, 2026, rerun on Nov 14 with the rewritten `gsl.py`; `tests/`, with `tests/results.md`), on the Roman data challenge's inputs: In the Fourier-space spectra, C_EE and C_gg agree bit for bit with an unoptimized C build (`-O0`) on every kept entry, and C_gs on 827 of 868, the others within 4.4e-16. In the real-space data vector, w agrees with it to 5.8e-15 and γt to 4.1e-12 at most, on small entries (2.9e-14 of the block's largest value), where the two C builds without fused multiply-adds (`-O0` and nofma) differ by at most 6.2e-14 (the cause is not settled); ξ± differ by up to 2.6e-6, at the smallest angle bin, from the derivatives of the Legendre polynomials near x = 1, where the rewritten `gsl.py` agrees with an extended-precision check to 1.4e-11 and the C differs from it by 2.6e-6 (Δχ² 7e-10 under the challenge's covariance). Apart from ξ± at the smallest angles, the Python against the default build is within the spread of the C's own builds; the covariance's Gaussian kernels agree bit for bit with the default build. Two translation errors were fixed on the way (`assembly_cov.py`, `gaussian_cov.py`). The pure Python is slow: a data vector in 4 to 5 minutes on one thread, against half a second for the C. The covariance's hot loops therefore have Numba kernels (`legacy/accel.py`; Numba 0.68.1), each beside the plain loop it replaces and identical to it bit for bit on the cases tested (`tests/test_kernels.py`); the RSD branch of the FFTLog coefficients (`_fftlog_execute_cov_coeffs_nb`) is not tested, since the bindings refuse a non-Limber covariance with RSD, as the C does. With the kernels the whole covariance runs in Python (1,414 s on one thread at full accuracy). At full accuracy it agrees with the C within the spread of the C's own builds in every block; at a coarse setting it differs by up to about three times that spread (whole matrix 2.2e-7 and 2.4e-7 against the default and `-O0` builds, which differ from each other by 7.1e-8). The timings are single runs, some concurrent with other runs, on a 4-core laptop (Intel Core i7-1165G7, under WSL2), not benchmarks. The C build fuses multiply-adds (`-march=native`) and sums some loops in SIMD order, where the Python rounds each operation and sums in order, except where it reproduces the SIMD intrinsics (`simde.py`). The conventions settled case by case during the translation, beyond those below, and what the translation and the first tests found outside the file at hand, with the batches' files: `notes/translation.md`.

## The version toggle

`pycosmolike.settings.cosmolike_version` selects the code the translation reproduces (`pycosmolike/settings.py`):

- `"3ab49b0"` (the default): the core translated here, as written. Its outputs are unchanged by the toggle (the real-space and Fourier-space vectors of the tests identical bit for bit, Nov 14, 2026).
- `"dc1"`: the June 2025 code used for the Roman data challenge DC1 and its Fisher paper (CoCoA aa1530b2, cocoa_roman_real 8a13be5, cocoa_roman_fourier 407a35a), as far as four known differences reach:
  1. **Galaxy–galaxy lensing in Limber.** Non-Limber galaxy–galaxy lensing came with core 7ce8a79 ("cosmo2D: non-Limber galaxy-galaxy lensing (C_gs_tomo, adopt_limber_gs)," Sep 28, 2026) and became the Roman default in cocoa_roman_real f75cc69 (Sep 28, 2026); under `"dc1"`, `init_adopt_limber_gs` keeps the Limber path whatever the likelihood passes.
  2. **The switch-to-Limber tolerance of the non-Limber w(θ), 0.01.** Core 8b3ec5a ("cosmo2D: w_gg_tomo switches to Limber at 0.2%, not 1%," Sep 30, 2026) made it 0.002 (`cosmo2D.c` line 1556; `cosmo2D.w_gg_tomo` here).
  3. **The P(k, z) grids and growth factor of the 2025 likelihoods.** cocoa_roman_real 2af6a0e ("Update with lmax option," Jul 21, 2025) replaced the 2025 grids; later commits refined the z grid (b1a1718, Sep 21, 2026), moved the growth factor to the dense z grid and to k = 0.05/Mpc (138696e, Sep 30, and bbe52df, Oct 3, 2026), and added the cb spectrum (62f38cf, Sep 30, 2026). These live in the likelihood, outside the translated code: Under `"dc1"`, the tests' `camb_inputs.py` builds the 2025 grids, G, and inputs (real and Fourier space differ).
  4. **CAMB 1.5.9, not 2.0.5.** CAMB is outside pycosmolike; CoCoA's CAMB pin changed in 74a1ccd3 (May 4, 2026). Under `"dc1"`, `camb_inputs.py` warns once if the CAMB it imports is not 1.5.9. `"dc1"` needs CAMB 1.5.9 in its own environment (the tests install it in a folder of its own and put that on `PYTHONPATH`).

  In Fourier space the 2025 code had Limber C_gs and C_gg; under `"dc1"` the Fourier assembly (`generic_interface.compute_X_N_masked`) takes the Limber C_gg too.

Set it before the interface is initialized, `settings.set_cosmolike_version("dc1")` after `from pycosmolike import settings`, or for scripts through the environment, `PYCOSMOLIKE_VERSION=dc1`; the translated code's caches are not keyed on it, so it is not to be changed after a data vector has been computed in the same process.

At the Fisher paper's maximum-likelihood points, `"dc1"` reproduces the paper's vectors to Δχ² 0.044 in real space (w 0.027) and 0.073 in Fourier space (C_gg 0.050), under the challenge's covariance, against 1.70 in each space for `"3ab49b0"` (with CAMB 2.0.5 and today's grids); the 2025 C build gives the paper's vectors to 7e-14. Two residuals, in w and in C_gg, are untraced, pending a bisection between the June 2025 code and 3ab49b0 (`tests/results.md`, Nov 14, 2026).

## Conventions (provisional)

The choices made for the translation, so that each Python function can be read, and later tested, beside its C.

**Structure**

- **One function per C function,** with the function's name and parameters as in C, in the same order and the same case. A C++ function in a namespace keeps its name; the namespace becomes the module (`cosmolike_interface::init_ntable_lmax` is `init_ntable_lmax` in the module of its file), and overloads get a suffix (`f`, `f_2`, as the site numbers them `f (2)`).
- **Pointers and arrays:** arrays are NumPy arrays (`float64` for `double`), changed in place where the C writes into them. A pointer to a scalar that the function writes is returned: the function returns `(value, <written scalars in parameter order>)`, or the tuple alone for a `void` function; a pointer parameter only written is still passed in (with any value), so that parameter lists match the C's.
- **Global structures:** each `typedef struct` of `structs.h` (and `structs_cluster.h`) becomes a plain class of the same name, its fields attributes with the C's names and zero values, as C's static storage gives; the global variables (`cosmology`, `like`, `tomo`, `redshift`, `survey`, `nuisance`, …) are module-level instances in `legacy/cosmolike/structs.py`, and a function writes `structs.cosmology.Omega_m`, so that each name's origin stays visible.
- **Static locals** (the caches kept between calls) become module-level variables of the function's module, named `_<function>_<variable>` (`_C_ss_tomo_limber_table`), with the C's initial values.
- **Macros:** a `#define` constant becomes a module constant of the same name; a function-like macro becomes a small function of the same name.
- **Calls** go through the callee's module, imported whole, since CosmoLike's files call each other in cycles: `from pycosmolike.legacy.cosmolike import cosmo3D`, then `cosmo3D.Pdelta(k, a)`.
- **Outside libraries** go through modules of the same calls, so that each line reads like the C's: `pycosmolike/legacy/gsl.py` for GSL (`gsl.gsl_spline_eval(...)`, `gsl.gsl_integration_glfixed(...)`), `fftw.py` for FFTW, `omp.py` for OpenMP's runtime calls, `simde.py` for SIMD intrinsics, and `log.py` for CosmoLike's logging (`log_fatal`, `log_debug`) and spdlog; Armadillo's vectors and matrices are NumPy arrays, and a pybind11 module definition becomes a dictionary of the names it exposes. These modules were written after the translation, from the calls the files make.

**Values**

- **Indices keep C's values** (0-based) and C's index order (`table[i][j]` is `table[i, j]`); pointer arithmetic becomes an offset index.
- **Bug for bug:** the C is reproduced exactly, its suspected bugs included. A `float` keeps its single-precision value (`float(np.float32(x))`), integer division stays integer division (`//`, truncated toward zero as C does: `int(a / b)` for operands of mixed sign), and sums keep the C's order (an explicit loop, not `np.sum`), so that results can match to the last bit in differential tests.

**Control flow**

- **OpenMP** pragmas become comments (`# OpenMP: parallel for over i (C line 812)`); the loops run in order.
- **`exit(1)`** becomes `raise SystemExit(1)`, after the message; `goto` becomes a loop, `break`, `continue`, or a flag, with the label in a comment.

**Reading it**

- **Docstrings:** the function's purpose in a sentence or two, then `Translates: <file>#<function> (<commit>)`, then the parameters and what is returned.
- **Type annotations** on every function's parameters and returns (`float`, `int`, `bool`, `str`, `np.ndarray`), from the C's declarations.
- **Blocks:** a blank line between logical blocks, and each block's opening comment ends with the C lines it translates: `# The Limber integrand (C lines 210–212).`
- **The site's points:** `# Suspected bug (see the page): …` where the site lists a suspected bug, cited by file and number where a comment needs the number (``# `cosmolike/bias.c`, suspected bug 1: …``; the developers' documented limitations as `known limitation <n>`), and `# Question (see the page): …` where it asks a question.
- **Checked** by compiling and by ruff (`pyproject.toml`: CosmoLike's names allowed, in their case; several statements on one line allowed, so that a line can mirror a line of the C), and run in the differential tests (`tests/`).

## Credit

CosmoLike is the work of its developers. Krause & Eifler (2017, [arXiv:1601.05779](https://arxiv.org/abs/1601.05779)) describe its multiprobe framework. The code translated here, cocoa-cosmolike-core and cocoa_roman_real, is developed within CoCoA, with Vivian Miranda as lead developer (by far the most commits in both repositories' git histories), and commits from Jiachuan Xu (the core) and from Haley Bowden and Tim Eifler (the Roman project). The C FAST-PT engine (`cfastpt/`, translated in `legacy/cfastpt/`) implements the FAST-PT method of McEwen et al. (2016, [arXiv:1603.04826](https://arxiv.org/abs/1603.04826)) and its tensor extension by Fang, Blazek, McEwen & Hirata (2017, [arXiv:1609.05978](https://arxiv.org/abs/1609.05978)). The non-Limber projections follow the method and the 2D-FFTLog of Fang, Krause, Eifler & MacCrann (2020a, [arXiv:1911.11947](https://arxiv.org/abs/1911.11947)) and Fang et al. (2020b, [arXiv:2004.04833](https://arxiv.org/abs/2004.04833)). None of them has reviewed this translation.
