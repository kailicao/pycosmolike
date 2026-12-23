# Differential tests against CosmoLike's C

These scripts run CoCoA's compiled Roman real-space module and pycosmolike's translation of it through the same calls, on the inputs of the Roman data challenge (DC1), and compare the two with each other and with the challenge's files. They were first run on Nov 13, 2026; the results are in `results.md`.

## What they need

The C builds, the checkouts they compile, and the challenge's data are not part of this repository. The scripts that build the C module and the Roman Fourier project are in `tools/c-builds/`, and the other development tools in `tools/` (its README); the build of the June 2025 code is not. `driver.py` finds the inputs through two environment variables:

- `PYCOSMOLIKE_CHECKOUTS`: the folder that holds read-only checkouts of `cocoa-cosmolike-core` and `cocoa_roman_real` (at the commits in the repository's README). By default, the folder that holds this repository.
- `PYCOSMOLIKE_BUILD`: the build folder. By default, `build/` in the checkouts' folder. It holds:
  - The C builds, one folder per variant (`c-default`, `c-nofma`, `c-O0`, `c-fastmath`; the flags are in `results.md`), each with the compiled module `cosmolike_roman_real_interface`. They compile the same sources and defines as `cocoa_roman_real/interface/MakefileCosmolike`, out of tree, from the two checkouts, with GCC 13.3, pybind11 2.13.6, and Armadillo 12.6, against SIMDe at 24fa542 (Nov 11, 2026) and carma 0.8.0 (507bdf7, Sep 28, 2026), both cloned for the builds. CoCoA's installation scripts (at 1b1bfc3b, Nov 4, 2026) pin carma v0.7.0 and SIMDe 71fd833 instead; the builds were not repeated at those pins.
  - CAMB and, for the covariance, getdist, installed into `pylib/` (`pip install --target <build>/pylib --no-deps camb getdist`); then `PYTHONPATH=<build>/pylib`, and `MPLCONFIGDIR` set to a writable folder.
  - The challenge, cloned into `roman_cpip_data_challenge/`, its Git LFS covariances fetched into `challenge_lfs/`, and a dataset folder (`dc1_real/`) of links to its files. The Fisher paper's code (`cpip-fisher-2025/`) gives the parameter points and its own model vectors.
  - For `fourier_project.py`, the Roman Fourier project, cloned into `cocoa_roman_fourier/` and built into `fourier/c-<variant>/`, with a dataset folder `fourier/dc1_fourier/`.

## How to run them

From the checkouts' folder, with the default layout (the repository in `pycosmolike/`, the build folder in `build/`):

```bash
# 1. CAMB once per parameter set: the arrays set_cosmology takes.
PYTHONPATH=build/pylib python pycosmolike/tests/camb_inputs.py pycosmolike/tests/params/dc1_real_ml.json build/camb_dc1_real_ml.npz 5.0

# 2. The data vector, from a C build or from the Python ("py").
OMP_NUM_THREADS=8 python pycosmolike/tests/driver.py c:default build/dc1_real dc1.dataset pycosmolike/tests/params/dc1_real_ml.json build/camb_dc1_real_ml.npz build/out/c-default_real_ml.npy
OMP_NUM_THREADS=1 python pycosmolike/tests/driver.py py build/dc1_real dc1.dataset pycosmolike/tests/params/dc1_real_ml.json build/camb_dc1_real_ml.npz build/out/py_real_ml.npy

# 3. The comparisons, per probe block (fractional differences; chi^2 under the challenge's covariance).
python pycosmolike/tests/compare.py build/out/py_real_ml.npy build/out/c-default_real_ml.npy build/dc1_real/dc1.mask "py vs C"
cd pycosmolike/tests && python chi2.py ../../build/out/py_real_ml.npy ../../build/out/c-default_real_ml.npy ../../build/dc1_real/dc1.mask ../../build/challenge_lfs/real/cov_dc1 "py vs C"
```

### The June 2025 code (`cosmolike_version` "dc1")

The same scripts, with `PYCOSMOLIKE_VERSION=dc1` (the repository's README, The version toggle) and CAMB 1.5.9, installed apart (`pip install --target <build>/trace/pylib159 --no-deps camb==1.5.9`), so that each environment imports its own CAMB:

```bash
# CAMB 1.5.9 on the 2025 likelihoods' grids (real: kmax 5; Fourier: kmax 20, the Fourier ML point has m_nu = 0).
PYCOSMOLIKE_VERSION=dc1 PYTHONPATH=build/trace/pylib159 python pycosmolike/tests/camb_inputs.py pycosmolike/tests/params/dc1_real_ml.json build/out/toggle/camb_dc1_real_ml_dc1.npz 5.0 real
PYCOSMOLIKE_VERSION=dc1 PYTHONPATH=build/trace/pylib159 python pycosmolike/tests/camb_inputs.py pycosmolike/tests/params/dc1_fourier_ml.json build/out/toggle/camb_dc1_fourier_ml_dc1.npz 20.0 fourier

# The vectors.
PYCOSMOLIKE_VERSION=dc1 OMP_NUM_THREADS=1 python pycosmolike/tests/driver.py py build/dc1_real dc1.dataset pycosmolike/tests/params/dc1_real_ml.json build/out/toggle/camb_dc1_real_ml_dc1.npz build/out/toggle/py_real_ml_dc1.npy
cd pycosmolike/tests && PYCOSMOLIKE_VERSION=dc1 python fourier_project.py dv py params/dc1_fourier_ml.json ../../build/out/toggle/camb_dc1_fourier_ml_dc1.npz ../../build/out/toggle/py_fourier_project_dc1.npy && cd ../..

# Against the Fisher paper's vectors and the 2025 C build's (Delta chi^2 under the challenge's covariance, max |frac| per block).
cd pycosmolike/tests && python dc1_compare.py real ../../build/out/toggle/py_real_ml_dc1.npy "py dc1"
python dc1_compare.py fourier ../../build/out/toggle/py_fourier_project_dc1.npy "py dc1"
```

The Fourier vector of `"dc1"` is the project's own assembly (`fourier_project.py`, the core's `compute_X_N_masked`), which reads the C_l tables as the 2025 Fourier project did; `fourier_dv.py` evaluates the spectra exactly at the multipoles and so does not reproduce the 2025 vectors. `dc1_compare.py` reads the paper's vectors from `cpip-fisher-2025/` and the 2025 C build's from `trace/out/` in the build folder (the June 2025 code built out of tree and run there with CAMB 1.5.9; it reproduces the paper's vectors to 7e-14).

`TRACE_EVERY=60` before `driver.py` prints the Python stack every 60 seconds, to see where a slow run is.

## Files

- `camb_inputs.py`: CAMB with the challenge's settings and the likelihood's grids and units; under `"dc1"`, the June 2025 likelihoods' grids and growth factor, with a warning if the CAMB imported is not 1.5.9.
- `driver.py`: the likelihood's `initialize` and setters, for either module. Every vector goes in as a float64 (or int32) NumPy array: With carma 0.8.0 (newer than CoCoA's pinned v0.7.0), lists arrive as zeros or garbage; not tested at the pin.
- `compare.py`, `chi2.py`: the real-space comparisons (fractional differences per probe block; Δχ² under the challenge's covariance).
- `dc1_compare.py`: a vector made with `cosmolike_version` `"dc1"` against the Fisher paper's and the 2025 C build's (real or Fourier space).
- `run_probe.py`: one probe's correlation functions (ξ±, γt, or w) alone, for chasing one probe.
- `fourier_dv.py`, `compare_fourier.py`: the Fourier-space vector, assembled from the interface's Limber spectra, and its comparison.
- `cov_run.py`, `cov_compare.py`: the core's covariance with the challenge's survey (`COV_LOW=1` for a coarse setting, `COV_SPACE=fourier` for the E-mode bands in place of real space), and its comparison with another run or with CosmoCov's file.
- `cov_points.py`: the core's forecast covariance at the nine points of the `main` branch's `tests/cov_points.py` (DC1's maximum-likelihood point with one parameter moved: the cosmology, a linear bias, a photo-z shift, NLA in the Gaussian part), from a C build or the translation, and `compare`, each part at each point against a reference folder (the C's spread across builds, and the `main` branch's archives); `COV_BOOST=2` (4, 8) runs the configuration's refined accuracy, for the reference's band (Dec 16, 2026: the results are in the `main` branch's `docs/checks/covariance.md`).
- `vector_points.py`: the real-space vector at a folder of points spread over the prior (parameters and CAMB tables, made by the `main` branch's `tests/vector_points.py`, which also compares), from a C build or the translation, in one process.
- `cov_trace.py`, `cov_trace_compare.py`: the Fourier covariance's matter tables call by call on chosen radial shells (`SHELLS`), from a C build or the Python, and two such traces compared array by array; they located the one shell behind the difference at full accuracy (`results.md`, Dec 8, 2026).
- `source_edge_switch.py`: the option `source_edge`, the far edge of the source integrals (no inputs).
- `baryons_hdf5.py`: a baryonic scenario of the HDF5 library (`init_baryons_contamination(sim, allsims)`), one per process, in the C or the translation (which reads the library with h5py): the masked real-space vector written for comparison (`results.md`, Dec 17, 2026).
- `halo_ia_vector.py`, `hod_gx_vector.py`: the real-space vector with the halo model's intrinsic alignments (`include_halo_IA`, through `set_nuisance_ia_halo`), and with the HOD galaxy spectra (`include_HOD_GX`, through `set_nuisance_hod`, the HOD of `params/hod_gx.json`; optionally the mass function of Tinker et al. 2008), from a C build or the Python, with the HOD's comparison in γt and w.
- `ia_luminosity_function.py`: NLA with a luminosity function (`IA_NLA_LF`), whose inputs no interface call sets: where the C and the Python stop with a shear probe, and the amplitude `A_IA_Joachimi` from each.
- `sweep_translation.py`: the option sweep of the branch `main` (the case table of its `dev/sweep.py`, read from a checkout of that branch), run through the translation's interface or a C build, one case per process.
- `dv_bench.py`: the time of the DC1 data vectors, real or Fourier space, from either module: the setup, the first vector, and the median of the vectors after it in one process, alternating two parameter points so that each recomputes every cosmology cache as a step of a chain does, each checked bit for bit against the first at its point.
- `cov_kernels.py`, `compare_kernels.py`: the covariance's Gaussian kernels on small synthetic inputs, and their comparison.
- `kernels_vs_c.py`: three translated functions against the C through ctypes, bit for bit: `csin_sincos` against glibc's `csin`, and `gaussian_wick_cov` and `gaussian_noise_pair_cov` against the functions a C build's library exports, on random inputs (`results.md`, Dec 8, 2026).
- `test_kernels.py`: each Numba kernel (`legacy/accel.py`) against the plain loop it replaces, on the DC1 setup (`ONLY=<name>` runs one case), compared bit for bit. It runs the kernels' public functions both ways on the cases it lists: the covariance's, which include the Sheth–Mo–Tormen bias and the Duffy concentration, then the data vector's (the real-space functions at LMAX = 3000, the Fourier spectra, `read_table` on the challenge's tables and on malformed texts, the inverse covariance); the RSD branch of the FFTLog coefficients is not reached, since the bindings refuse a non-Limber covariance with RSD, as the C does. With the kernels, the full covariance runs in Python in 1,414 s on one thread (Nov 13, 2026) and 242.7 s on four threads with the parallel kernels (Nov 17; single runs on a 4-core laptop; `results.md`), the real-space data vector in 1.1 s after a 4.2 s setup; `PYCOSMOLIKE_NO_NUMBA=1` turns them off. `SAMPLE_TO=<file>` makes `cov_run.py` write a sampling profile of where the Python spends its time.
- `test_npyio.py`: the NPY path (the repository's README, Conventions: The NPY path) against the text path: each DC1 table's binary copy against its parse, bit for bit, the errors of a missing file and a malformed text, the covariance's kept inverse (bit for bit with the computed one; a miss writes, a hit loads; a changed mask or covariance misses; a damaged or missing copy is computed again), and the real-space vector and both Fourier vectors (`fourier_dv.py`, `fourier_project.py`) run on both paths and compared bit for bit, with their setup times (`INVERSES=0` skips the inverse, `VECTORS=0` the vectors).
- `fourier_project.py`: the Roman Fourier project, built as above, driven as its likelihood does, and its comparisons (its docstring gives the commands).
- `params/`: the parameter points (`dc1_*_ml.json`, the Fisher paper's maximum-likelihood points; `dc1_*_assumed_truth.json`, round values near them, since the challenge does not publish its truth; `example1_frozen.json`, the Roman project's frozen test point).
- `results.md`: the results table.
