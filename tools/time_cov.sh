#!/usr/bin/env bash
# The covariance's time at full accuracy on one thread, compiling left out: for each tree given, with a Numba cache
# folder of its own (new, under the out folder), the covariance runs once to compile and once more, timed
# (tests/cov_run.py; the whole run, the setup included, by the clock); one tree at a time, so that nothing else runs
# beside a timing. With two or more trees, the timed runs' archives can then be compared (tools/cov_compare.py).
# Usage, from anywhere: bash time_cov.sh <out folder> <tree> [tree ...]     (log: <out folder>/times.log)
# The build folder is tests/driver.py's.
set -u
O=$(realpath -m $1); shift; mkdir -p $O; L=$O/times.log
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYCOSMOLIKE_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for t in "$@"; do
  t=$(realpath $t); n=$(basename $t)
  export NUMBA_CACHE_DIR=$O/cache/$n
  for r in compile timed; do
    echo "== $n, $r, start $(date +%H:%M:%S)" >> $L
    s=$(date +%s.%N); (cd $t/tests && python cov_run.py py params/dc1_real_ml.json $O/$n-cov.npz) > $O/$n-$r.log 2>&1
    rc=$?; echo "Covariance: $(echo "$(date +%s.%N) - $s" | bc) s, the whole run (rc=$rc)" >> $L
  done
done
echo "done $(date +%H:%M:%S)" >> $L
grep -A1 "timed" $L | grep "^Covariance:\|^==" 
