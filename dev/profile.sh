#!/usr/bin/env bash
# Where the real-space vector's time goes, one thread: by compiled kernel (dev/kernel_times.py), the classes' own
# Python around the kernels (dev/python_times.py), and cProfile's view of both (dev/profile_steady.py).
# Usage, from the repository's top folder: bash dev/profile.sh <out folder> [rounds]
set -u
P=$(pwd); O=$(realpath -m $1); N=${2:-20}; mkdir -p $O
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYCOSMOLIKE_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python dev/kernel_times.py $P $O/kernels.txt $N > $O/kernels.out 2>&1
python dev/python_times.py $P $O/python.txt $N > $O/python.out 2>&1
python dev/profile_steady.py $P $O/profile.txt $N > $O/profile.out 2>&1
head -n 12 $O/kernels.txt | cut -c1-160
