#!/usr/bin/env bash
# Every check of the package on one tree, one process at a time on one thread: the scripts import only the package
# (dev/import_check.py); the imports and names written in the documents (dev/doc_imports.py); the names of the package's
# top (tests/top_names.py); every module imports; the frozen references (tests/test_references.py: the vectors, the
# covariance at low and at full accuracy, the covariance in Fourier space at low accuracy, the vector with the halo
# model's intrinsic alignments, the vector with the HOD galaxy spectra, the halo model's shared functions, and, if CAMB
# 1.5.9 is given, the vectors under "dc1"); the guards, the plain loops behind two kernels (tests/plain_loops.py), the
# covariance's CAMB run against the core's (tests/camb_tables.py) and the Roman project's configuration against its own
# (tests/roman_configuration.py), the configuration from YAML, the Fourier project's comparison of two vectors, and the
# cache paths (tests/cache_paths.py); the covariance at low accuracy after activate() (dev/cov_after_activate.py,
# against tests/cov.py's run) and from the example with no checkout of the core or the Roman project on Python's path;
# and, if a snapshot of the translation's global state is given (dev/README.md says where one is taken), this tree's
# state against it.
# Usage, from the repository's top folder: bash dev/check_main.sh <out folder> [low]
#   low: leave out the covariance at full accuracy (about 4 minutes).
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
fi
say "the frozen references: covariance at low accuracy"; N=13 run env COV_LOW=1 python test_references.py covariance
say "the frozen references: covariance in Fourier space at low accuracy"
N=13 run env COV_LOW=1 python test_references.py covariance-fourier
say "the frozen references: the vector with the halo model's intrinsic alignments"
N=3 run python test_references.py real-halo-ia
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
say "done"
grep -c "DIFFERENT\|FAILED\|BEYOND\|Traceback\|rc=[1-9]\|[1-9][0-9]* differ$" $L | sed 's/^/problems flagged: /' | tee -a $L
