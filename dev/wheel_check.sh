#!/usr/bin/env bash
# The package as a user installs it. A wheel (given, or built by `pip wheel --no-deps --no-build-isolation`, which
# needs pyproject.toml's build backend installed, from a copy of this tree in the out folder, so that the build's own
# folders stay out of the tree, which is checked to be left as it was) must hold every file of pycosmolike/
# (but compiled bytecode) and the license texts that LICENSE names. Installed by `pip install --no-deps --target` into
# an empty folder, it then runs from a copy of tests/, examples/, and docs/ outside the clone, where the only package on
# the path is the installed one: the names of its top, the guards, the configuration from YAML, the frozen references
# (the vectors, and the covariance at low accuracy), the cache paths, and the two examples (the data vector against the
# frozen reference, bit for bit; the covariance at low accuracy saved as <out folder>/cov-low.npz, and compared array by
# array with a reference archive if one is given).
# Usage, from the repository's top folder: bash dev/wheel_check.sh <out folder> [wheel or -] [reference low.npz]
# Needs PYCOSMOLIKE_DATA, and on PYTHONPATH CAMB and the code the covariance borrows (tests/README.md). The out folder
# is to be new or empty. Ends with "problems flagged: <n>" (log: <out folder>/wheel.log).
set -u
P=$(pwd); O=$(realpath -m $1); W=${2:--}; R=${3:-}
mkdir -p $O; L=$O/wheel.log; : > $L
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYCOSMOLIKE_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR=$O/numba PYTHONPYCACHEPREFIX=$O/pycache
say() { echo "== $* ($(date +%H:%M:%S))" | tee -a $L; }
run() { "$@" > $O/last.txt 2>&1; rc=$?; grep -v "\[info\]\|\[warning\]\|Matter shell" $O/last.txt | tail -${N:-3} | cut -c1-200 >> $L; echo "   rc=$rc" >> $L; }
flagged() { grep -c "DIFFERENT\|FAILED\|Traceback\|rc=[1-9]" $L | sed 's/^/problems flagged: /' | tee -a $L; }
need() { [ $rc = 0 ] || { say "stopped: the step above is needed by the rest"; flagged; exit 1; }; }  # a setup step

if [ "$W" = "-" ]; then
  say "the wheel, built from this tree"
  ( cd $P && find . -path ./.git -prune -o -print | sort ) > $O/tree-before.txt
  run mkdir -p $O/src; need
  run bash -c "cd $P && tar --exclude=./.git --exclude=./build --exclude='./*.egg-info' --exclude='__pycache__' -cf - . | tar -xf - -C $O/src"
  need
  run python -m pip wheel --no-deps --no-build-isolation -w $O/dist $O/src
  need; W=$(ls $O/dist/pycosmolike-*.whl | head -1)
  say "the tree left as it was"
  ( cd $P && find . -path ./.git -prune -o -print | sort ) > $O/tree-after.txt
  run bash -c "diff $O/tree-before.txt $O/tree-after.txt && echo 'IDENTICAL: no file added or removed' || { echo DIFFERENT; exit 1; }"
fi
W=$(realpath $W)
say "the wheel's files: $(basename $W)"
( cd $P && find pycosmolike -type f ! -path '*__pycache__*' ! -name '*.pyc' | sort ) > $O/tracked.txt
N=6 run python - $W $O/tracked.txt $P/LICENSE <<'EOF'
import os, sys, zipfile
wheel, tracked, license = sys.argv[1:4]
names = zipfile.ZipFile(wheel).namelist()
missing = [f for f in open(tracked).read().split() if f not in names]
dist_info = [n for n in names if ".dist-info/" in n]
texts = ["LICENSE"]  # and, if LICENSE names the folder LICENSES/, every text in it
if "LICENSES/" in open(license).read():
    texts += sorted(os.listdir(os.path.join(os.path.dirname(license), "LICENSES")))
missing += [t for t in texts if not any(n.endswith("/" + os.path.basename(t)) for n in dist_info)]
print(len(names), "files in the wheel;", len(missing), "missing" + "".join(f"\n  {m}" for m in missing))
sys.exit(1 if missing else 0)
EOF
say "installed into an empty folder"
run python -m pip install --no-deps --no-index --target $O/site $W; need
run mkdir -p $O/user; need
run cp -r $P/tests $P/examples $P/docs $O/user/; need
export PYTHONPATH=$O/site:${PYTHONPATH:-}
U=$O/user; run cd $U/tests; need
say "the package imported is the installed one"
run python -c "import pycosmolike, sys; f = pycosmolike.__file__; print(f); sys.exit(0 if f.startswith('$O/site/') else 1)"
need
say "the names of the package's top"; run python top_names.py $U
say "the guards"; run python guards.py $U
say "the configuration from YAML"; run python config_yaml.py $U
say "the frozen references: vectors"; N=12 run python test_references.py vectors
say "the frozen references: covariance at low accuracy"; N=13 run env COV_LOW=1 python test_references.py covariance
say "the cache paths"
run python cache_paths.py $U model $O; run python cache_paths.py $U fresh $O; run python cache_paths.py $U compare $O
say "the data-vector example against the frozen reference"
run python $U/examples/roman_datavector.py $PYCOSMOLIKE_DATA/dc1_real dc1.dataset params/dc1_real_ml.json \
  $PYCOSMOLIKE_DATA/camb_dc1_real_ml.npz $O/dv.npy
run python -c "
import numpy as np, sys
a, b = np.load('$O/dv.npy'), np.load('references/real_ml.npy')
same = a.shape == b.shape and a.tobytes() == b.tobytes(); print('IDENTICAL' if same else 'DIFFERENT'); sys.exit(0 if same else 1)"
say "the covariance example at low accuracy"
run python $U/examples/roman_covariance.py params/dc1_real_ml.json $PYCOSMOLIKE_DATA $O/cov-low.npz low
if [ -n "$R" ]; then
  run python -c "
import numpy as np, sys
a, b = np.load('$O/cov-low.npz'), np.load('$R')
diff = [k for k in sorted(set(a.files) | set(b.files)) if k not in a.files or k not in b.files
        or a[k].shape != b[k].shape or a[k].tobytes() != b[k].tobytes()]
print(len(a.files), 'arrays,', 'IDENTICAL' if not diff else f'DIFFERENT: {diff}'); sys.exit(1 if diff else 0)"
fi
say "done"
flagged
