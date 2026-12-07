#!/usr/bin/env bash
# Every check of this branch on one tree, one process at a time: every module imports; the translation's DC1
# products (the real-space vector at the Fisher paper's maximum-likelihood point, the Fourier project's vector, the
# covariance at low accuracy and, unless "low", at full accuracy on one and on four threads), written into the out
# folder and, if a reference folder is given (this script's out folder from another tree, such as the tree before a
# change), compared with it bit for bit; and the full kernel test (tests/test_kernels.py, each Numba kernel against
# its plain loop) on one and four threads. If the C build c-default is in the build folder, the real-space vector is
# also compared with the C's (tests/compare.py).
# Usage, from the repository's top folder: bash tools/check_legacy.sh <out folder> [reference folder] [low]
# Needs, in the build folder (tests/driver.py's BUILD): dc1_real/ and camb_dc1_real_ml.npz (tests/camb_inputs.py), and
# the Fourier project's build and dataset (tools/c-builds/README.md); its CAMB tables are made once if missing.
set -u
P=$(pwd); O=$(realpath -m $1); REF=${2:-}; LOW=${3:-}
[ "$REF" = low ] && { REF=""; LOW=low; }
[ -n "$REF" ] && REF=$(realpath $REF)
mkdir -p $O; L=$O/checks.log; : > $L
B=$(cd $P/tests && python -c "import driver; print(driver.BUILD)")
PJ=$P/tests/params/dc1_real_ml.json; PF=$P/tests/params/dc1_fourier_ml.json
one() { export OMP_NUM_THREADS=$1 NUMBA_NUM_THREADS=$1 PYCOSMOLIKE_THREADS=$1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; }
say() { echo "== $* ($(date +%H:%M:%S))" | tee -a $L; }
run() { "$@" > $O/last.txt 2>&1; rc=$?; grep -v "\[info\]\|\[warning\]\|Matter shell" $O/last.txt | tail -${N:-3} | cut -c1-200 >> $L; echo "   rc=$rc" >> $L; }
same() { [ -z "$REF" ] && return; if [ "${1##*.}" = npz ]; then run python $P/tools/npz_same.py $O/$1 $REF/$1;
         else cmp -s $O/$1 $REF/$1 && echo "   $1: same bytes as the reference" >> $L || echo "   $1: DIFFERENT from the reference" >> $L; fi; }
one 1
say "every module imports"
N=4 run python -c "
import importlib, pathlib, sys
sys.path.insert(0, '.')
bad = []
for f in sorted(pathlib.Path('pycosmolike').rglob('*.py')):
    m = '.'.join(f.with_suffix('').parts).removesuffix('.__init__')
    if m.endswith('tinker_emulator'):
        continue  # needs the emulator's optional dependencies
    try:
        importlib.import_module(m)
    except Exception as e:
        bad.append((m, repr(e)[:120]))
print(len(bad), 'modules failed to import'); [print(' ', b) for b in bad]"
cd $P/tests
say "the real-space vector"; run python driver.py py $B/dc1_real dc1.dataset $PJ $B/camb_dc1_real_ml.npz $O/real.npy; same real.npy
if [ -d $B/c-default ]; then
  say "against the C (c-default)"
  run python driver.py c:default $B/dc1_real dc1.dataset $PJ $B/camb_dc1_real_ml.npz $O/real_c.npy
  # The C module, as built here, ends every process with a segmentation fault at exit, after its work (README): not counted.
  [ $rc = 139 ] && [ -s $O/real_c.npy ] && sed -i '$ s/rc=139$/exit code 139, the C module'"'"'s crash at exit, after the vector was saved/' $L
  N=8 run python compare.py $O/real.npy $O/real_c.npy $B/dc1_real/dc1.mask "translation vs C"
fi
CF=$B/fourier/camb_dc1_fourier_ml.npz
[ -f $CF ] || { say "CAMB for the Fourier project (once)"; run python fourier_project.py camb $PF $CF; }
say "the Fourier project's vector"; run python fourier_project.py dv py $PF $CF $O/fourier.npy; same fourier.npy
say "the covariance at low accuracy"; run env COV_LOW=1 python cov_run.py py $PJ $O/cov_low.npz; same cov_low.npz
if [ "$LOW" != low ]; then
  say "the covariance at full accuracy, one thread"; run python cov_run.py py $PJ $O/cov_full.npz; same cov_full.npz
  say "the covariance at full accuracy, four threads"; one 4; run python cov_run.py py $PJ $O/cov_full_t4.npz; one 1
  [ -f $O/cov_full.npz ] && run python $P/tools/npz_same.py $O/cov_full_t4.npz $O/cov_full.npz
fi
say "the full kernel test on one and four threads"; one 4; N=2 run env THREADS=1,4 python test_kernels.py; one 1
say "done"
grep -c "DIFFERENT\|FAILED\|Traceback\|rc=[1-9]" $L | sed 's/^/problems flagged: /' | tee -a $L
