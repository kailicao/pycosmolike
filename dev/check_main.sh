#!/usr/bin/env bash
# Every check of the package on one tree, one process at a time on one thread: the scripts import only the package
# (dev/import_check.py); the imports and names written in the documents (dev/doc_imports.py), and their links
# (dev/doc_links.py); the names of the package's top (tests/top_names.py); every module imports; the frozen references (tests/test_references.py: the vectors, the
# covariance at low and at full accuracy, the covariance in Fourier space at low accuracy, the vector with the halo
# model's intrinsic alignments, the vector with TATT alignments, the vector with the HOD galaxy spectra, the halo
# model's shared functions, and, if CAMB 1.5.9 is given, the vectors under "dc1"); the guards, the plain loops
# behind two kernels (tests/plain_loops.py), the
# covariance's CAMB run against the core's (tests/camb_tables.py) and the Roman project's configuration against its own
# (tests/roman_configuration.py), the configuration from YAML, the Fourier project's comparison of two vectors, and the
# cache paths (tests/cache_paths.py); the covariance at low accuracy after activate() (dev/cov_after_activate.py,
# against tests/cov.py's run) and from the example with no checkout of the core or the Roman project on Python's path;
# and, if a snapshot of the translation's global state is given (dev/README.md says where one is taken), this tree's
# state against it; the Fisher module's pieces (tests/fisher_unit.py); the covariance at a moved point
# (tests/cov_point.py); the RSD switch (tests/rsd_switch.py flip) and RSD in the covariance (tests/cov_rsd.py); the
# likelihood whose covariance follows the point (tests/varying_covariance.py); massive neutrinos in the covariance
# (tests/cov_neutrinos.py); the realization generator (tests/realizations.py); the driver for a design of points
# (tests/design.py); a footprint beyond the cap (tests/footprint.py); feedback as a provider (tests/feedback.py);
# systematics templates (tests/templates.py); the CMB lensing prototype (tests/cmb_lensing.py); each model with its
# own state (tests/model_state.py); band centers or averages (tests/fourier_bands.py); the mock generator (tests/mocks.py); the
# covariance with the HOD and its one-halo term (tests/cov_hod.py); exact derivatives by dual numbers (tests/autodiff.py);
# the covariance's sums over multipoles on nodes (tests/cov_nodes.py); the covariance's Fourier bands
# (tests/cov_bands.py); the covariance's Gaussian part on the data vector's spectra (tests/cov_spectra.py);
# the provider's options and the lens stretch (tests/tables_options.py); magnification, alignments, and feedback in
# the covariance's parts (tests/cov_model_options.py).
# Then flat sky (tests/angular_bins.py); nonlinear bias and TATT in the covariance (tests/cov_second_order.py); the names
# of the sets of covariance choices (tests/cov_choice_sets.py); a joint likelihood (tests/joint_likelihood.py); the
# magnification of 2025 (tests/nonlimber_magnification.py); and the smooth data vector (tests/smooth_vector.py).
# At full accuracy only, the coarse and middle accuracies' errors (tests/cov_accuracy.py), the covariance at the 14 moved points against their frozen hashes (tests/cov_points.py)
# and the Fisher module against Table 1 of Cao et al. (2026) as today's C computes it (tests/fisher_table1.py).
# Usage, from the repository's top folder: bash dev/check_main.sh <out folder> [low]
#   low: leave out the covariance at full accuracy, the moved points, and Table 1 (about 15 minutes).
# Optional environment: CAMB159 (a folder holding CAMB 1.5.9, for "dc1"); TRANSLATION_STATE (a snapshot .pkl).
# The inputs' folder (PYCOSMOLIKE_DATA) and the code the covariance borrows are as tests/README.md says.
set -u
P=$(pwd); O=$(realpath -m $1); mkdir -p $O; L=$O/checks.log; : > $L
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYCOSMOLIKE_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
say() { echo "== $* ($(date +%H:%M:%S))" | tee -a $L; }
run() { "$@" > $O/last.txt 2>&1; rc=$?; grep -v "\[info\]\|\[warning\]\|Matter shell" $O/last.txt | tail -${N:-3} | cut -c1-200 >> $L; echo "   rc=$rc" >> $L; }
say "the scripts of tests/, examples/, and dev/ import only the package"
run python dev/import_check.py $P
say "the imports and names written in the documents"; run python dev/doc_imports.py $P
say "the links of the documents"; run python dev/doc_links.py $P
say "the names of the package's top"; ( cd tests && run python top_names.py $P )
say "every module imports"
N=4 run python -c "
import importlib, pathlib, sys
sys.path.insert(0, '.')
bad = []
for f in sorted(pathlib.Path('pycosmolike').rglob('*.py')):
    m = '.'.join(f.with_suffix('').parts).removesuffix('.__init__')
    if m == 'pycosmolike.cobaya':
        continue  # Cobaya is optional
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append((m, repr(e)[:150]))
print(len(bad), 'modules failed to import'); [print(' ', b) for b in bad]"
cd $P/tests
say "the frozen references: vectors"; N=12 run python test_references.py vectors
say "the frozen references: real space with the HOD galaxy spectra"; N=3 run python test_references.py hod-gx
if [ -n "${CAMB159:-}" ]; then
  say "the frozen references: vectors under dc1"
  N=6 run env PYCOSMOLIKE_VERSION=dc1 PYTHONPATH=$CAMB159:${PYTHONPATH:-} python test_references.py vectors-dc1
  say "the source edge fixed at the table's top, against the 2025 C's derivative"
  N=6 run env PYTHONPATH=$CAMB159:$P:${PYTHONPATH:-} python source_edge.py
fi
say "the frozen references: covariance at low accuracy"; N=13 run env COV_LOW=1 python test_references.py covariance
say "the frozen references: covariance in Fourier space at low accuracy"
N=13 run env COV_LOW=1 python test_references.py covariance-fourier
say "the frozen references: the vector with the halo model's intrinsic alignments"
N=3 run python test_references.py real-halo-ia
say "the frozen references: the vector with TATT alignments (nonzero B-modes)"
N=3 run python test_references.py real-tatt
say "the frozen references: the halo model's shared functions"; N=11 run python test_references.py halo-shared
if [ "${2:-}" != low ]; then
  say "the frozen references: covariance at full accuracy"; N=13 run python test_references.py covariance
fi
say "the guards"; run python guards.py $P
say "the plain loops behind two kernels"; N=4 run python plain_loops.py $P
say "the covariance's CAMB run against the core's"; run python camb_tables.py $P
say "the Roman project's covariance configuration against its own"; run python roman_configuration.py $P
say "the configuration from YAML"; run python config_yaml.py $P
say "the Fourier project's comparison of two vectors (the frozen references 0 0 and 1 1)"
N=4 run python fourier_project.py compare references/fourier00.npy references/fourier11.npy
say "the cache paths: the classes' sequence of points, its last against a fresh Model"
mkdir -p $O/cache_paths
run python cache_paths.py $P model $O/cache_paths
run python cache_paths.py $P fresh $O/cache_paths
N=4 run python cache_paths.py $P compare $O/cache_paths
say "the covariance at low accuracy (the reference for the next step; cov.py compares it with itself)"
run env COV_LOW=1 python cov.py $P $O/low.npz $O/low.npz
say "the covariance at low accuracy after activate(), against it"
N=6 run env COV_LOW=1 python $P/dev/cov_after_activate.py $P $O/low_after_activate.npz $O/low.npz
say "the forecast's covariance at low accuracy with no checkout on Python's path (the example), against it"
NO_CHECKOUT=$(echo "${PYTHONPATH:-}" | tr ':' '\n' | while read d; do
  [ -n "$d" ] && [ ! -e "$d/cosmolike_notebook_utils" ] && [ ! -e "$d/roman_real_covariance.py" ] && printf '%s:' "$d"; done)
run env PYTHONPATH=$P:$NO_CHECKOUT python $P/examples/roman_covariance.py $P/tests/params/dc1_real_ml.json \
  $PYCOSMOLIKE_DATA $O/forecast_low.npz low
run python $P/dev/npz_same.py $O/forecast_low.npz $O/low.npz
if [ -n "${TRANSLATION_STATE:-}" ]; then
  say "the global state against the translation's"
  run python $P/dev/state.py $P $O/state.pkl
  run python $P/dev/state.py compare $TRANSLATION_STATE $O/state.pkl
fi
export PYTHONPATH=$P:${PYTHONPATH:-}  # the scripts below import the package from Python's path
say "the Fisher module's pieces"; N=11 run python fisher_unit.py
say "the provider's options and the lens stretch"; N=16 run python tables_options.py
say "what a covariance takes from its point and tables"; N=8 run python cov_points_state.py
say "the super-sample part's choices"; N=8 run python cov_super_sample.py
say "one bin on the full sky, the exact biases"; N=8 run python single_bin.py
say "galaxies at z = 0 in the covariance"; N=8 run python cov_nz_at_zero.py
say "TATT's kernels against the plain loops"; N=8 run python tatt_kernels.py; N=8 run python cov_tatt.py
say "the README's examples"; N=8 run python readme_examples.py
say "the covariance at a moved point (covariance_at against a fresh covariance)"; N=8 run python cov_point.py
say "the RSD switch flipped between models"; N=4 run python rsd_switch.py flip
say "RSD in the covariance's Gaussian part (low accuracy)"; N=10 run python cov_rsd.py
say "the likelihood whose covariance follows the point"; N=12 run python varying_covariance.py
say "massive neutrinos in the covariance (the option neutrinos: cb)"; N=13 run python cov_neutrinos.py
say "the realization generator"; N=14 run python realizations.py
say "the mock generator"; N=16 run python mocks.py
say "the covariance with the HOD"; N=16 run python cov_hod.py
say "exact derivatives by dual numbers"; N=4 run python autodiff.py
say "the covariance's sums on nodes (the option gaussian_nodes)"; N=10 run python cov_nodes.py
say "the driver for a design of points"; N=15 run python design.py $O
say "a footprint beyond the spherical cap"; N=10 run python footprint.py
say "baryonic feedback as a provider"; N=10 run python feedback.py
say "each piece by itself, against its definition"; N=10 run python pieces.py
say "gravity and growth beyond w0 and wa"; N=10 run python gravity.py
say "each model with its own state (the swap mode); the run-mode latch"; N=22 run python model_state.py
say "band centers or band averages in the Fourier vector"; N=8 run python fourier_bands.py
say "the covariance's Fourier bands (the choice fourier_bands)"; N=12 run python cov_bands.py
say "the covariance's Gaussian part on the vector's spectra (the choice spectra)"; N=14 run python cov_spectra.py
for o in magnification alignments feedback feedback_hod stretch; do
  say "the covariance's option $o"; N=9 run python cov_model_options.py $o
done
say "systematics templates"; N=6 run python templates.py
say "the CMB lensing prototype"; N=6 run python cmb_lensing.py
say "CMB lensing beside the 3x2pt covariance"; N=6 run python cmb_covariance.py
say "flexion's spectra"; N=2 run python flexion.py
for o in vector covariance; do say "flat sky and angular bins, $o"; N=8 run python angular_bins.py $o; done
for o in kernels zero b2 TATT evolving; do say "nonlinear bias and TATT in the covariance, $o"; N=8 run python cov_second_order.py $o; done
say "the names of the core's sets of covariance choices"; N=8 run python cov_choice_sets.py
say "a joint likelihood with CMB lensing and templates (needs Cobaya)"; N=8 run python joint_likelihood.py
say "the lenses' magnification of 2025"; N=6 run python nonlimber_magnification.py
say "the data vector smooth in the parameters"; N=9 run python smooth_vector.py
if [ "${2:-}" != low ]; then
  say "the covariance at the moved points against their frozen hashes (low accuracy)"
  mkdir -p $O/cov_points
  for q in $(python cov_points.py --list); do run python cov_points.py run $q $O/cov_points; done
  N=16 run python cov_points.py check $O/cov_points
  for o in real fourier; do say "the covariance's coarse and middle accuracies, $o"; N=8 run python cov_accuracy.py $o; done
  say "the Fisher module against Table 1 (today's C)"; N=2 run python fisher_table1.py
fi
say "done"
grep -c "DIFFERENT\|FAILED\|BEYOND\|Traceback\|rc=[1-9]\|[1-9][0-9]* differ$" $L | sed 's/^/problems flagged: /' | tee -a $L
