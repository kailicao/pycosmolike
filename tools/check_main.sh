#!/usr/bin/env bash
# Every check of this branch on one tree, one process at a time on one thread: every module imports; the frozen
# references (tests/test_references.py: the vectors, the covariance at low and at full accuracy, and, if CAMB 1.5.9
# is given, the vectors under "dc1"); the guards and the configuration from YAML; the covariance at low
# accuracy after activate() (tools/cov_after_activate.py, against tests/oo_cov.py's run); and, if a snapshot of the
# translation's global state is given (the legacy branch's tools/state.py), this tree's state against it.
# Usage, from the repository's top folder: bash tools/check_main.sh <out folder> [low]
#   low: leave out the covariance at full accuracy (about 4 minutes).
# Optional environment: CAMB159 (a folder holding CAMB 1.5.9, for "dc1"); LEGACY_STATE (a snapshot .pkl).
# The build folder and the checkouts are tests/driver.py's (PYCOSMOLIKE_BUILD, PYCOSMOLIKE_CHECKOUTS).
set -u
P=$(pwd); O=$(realpath -m $1); mkdir -p $O; L=$O/checks.log; : > $L
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYCOSMOLIKE_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
say() { echo "== $* ($(date +%H:%M:%S))" | tee -a $L; }
run() { "$@" > $O/last.txt 2>&1; rc=$?; grep -v "\[info\]\|\[warning\]\|Matter shell" $O/last.txt | tail -${N:-3} | cut -c1-200 >> $L; echo "   rc=$rc" >> $L; }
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
if [ -n "${CAMB159:-}" ]; then
  say "the frozen references: vectors under dc1"
  N=6 run env PYCOSMOLIKE_VERSION=dc1 PYTHONPATH=$CAMB159:${PYTHONPATH:-} python test_references.py vectors-dc1
fi
say "the frozen references: covariance at low accuracy"; N=13 run env COV_LOW=1 python test_references.py covariance
if [ "${2:-}" != low ]; then
  say "the frozen references: covariance at full accuracy"; N=13 run python test_references.py covariance
fi
say "the guards"; run python oo_guards.py $P
say "the configuration from YAML"; run python oo_config.py $P
say "the covariance at low accuracy (the reference for the next step; oo_cov.py compares it with itself)"
run env COV_LOW=1 python oo_cov.py $P $O/low.npz $O/low.npz
say "the covariance at low accuracy after activate(), against it"
N=6 run env COV_LOW=1 python $P/tools/cov_after_activate.py $P $O/low_after_activate.npz $O/low.npz
if [ -n "${LEGACY_STATE:-}" ]; then
  say "the global state against the translation's"
  run python $P/tools/state.py $P $O/state.pkl
  run python $P/tools/state.py compare $LEGACY_STATE $O/state.pkl
fi
say "done"
grep -c "DIFFERENT\|FAILED\|BEYOND\|Traceback\|rc=[1-9]\|[1-9][0-9]* differ$" $L | sed 's/^/problems flagged: /' | tee -a $L
