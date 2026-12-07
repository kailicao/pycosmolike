#!/usr/bin/env bash
# Build cocoa_roman_real's interface module out of tree, as its
# interface/MakefileCosmolike does, with the floating-point flags of a variant.
# Usage: build_c.sh <variant>   (default | nofma | O0 | fastmath)
# Output: <build folder>/c-<variant>/cosmolike_roman_real_interface.so (tests/driver.py's load("c:<variant>")).
# What it needs: README.md in this folder.
set -euo pipefail
# The folders, as tests/driver.py finds them: the checkouts (PYCOSMOLIKE_CHECKOUTS, by default the folder that holds
# this repository) and the build folder (PYCOSMOLIKE_BUILD, by default build/ in the checkouts' folder).
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
CHECKOUTS="${PYCOSMOLIKE_CHECKOUTS:-$(dirname "$REPO")}"
BUILD="${PYCOSMOLIKE_BUILD:-$CHECKOUTS/build}"
V="${1:?variant}"
ROOT="$BUILD/root"
CODE="$ROOT/external_modules/code"
OUT="$BUILD/c-$V"
# The computer's compilers and libraries, if they are not the system's: <build folder>/env.sh, sourced if present.
[ -f "$BUILD/env.sh" ] && . "$BUILD/env.sh"
# CoCoA installs carma as carma.h; the shim lets the core's #include <carma.h> find carma 0.8.0's header.
# The core's sources as CoCoA lays them out (external_modules/code/), linked from the core's checkout and SIMDe's clone.
mkdir -p "$CODE" "$ROOT/.local/include"
for d in cfastpt cosmolike log.c; do [ -e "$CODE/$d" ] || ln -s "$CHECKOUTS/cocoa-cosmolike-core/$d" "$CODE/$d"; done
[ -e "$CODE/simde" ] || ln -s "$BUILD/simde" "$CODE/simde"
[ -f "$ROOT/.local/include/carma.h" ] || printf '// Shim: CoCoA installs carma as carma.h\n#include "carma"\n' > "$ROOT/.local/include/carma.h"
mkdir -p "$OUT"
cd "$OUT"

# The Makefile's optimized flags (strict IEEE, OpenMP).
STRICT="-fno-fast-math -fno-associative-math -frounding-math -ftrapping-math -fomit-frame-pointer -fopenmp -fsignaling-nans -funroll-loops -ftree-vectorize"
case "$V" in
  default)  FP="-O3 -march=native -flto=auto $STRICT" ;;                       # as CoCoA builds (GCC contracts a*b+c: -ffp-contract=fast)
  nofma)    FP="-O3 -march=native -flto=auto $STRICT -ffp-contract=off" ;;     # same, no fused multiply-adds
  O0)       FP="-O0 -fopenmp -ffp-contract=off" ;;                   # unoptimized, no FMA, no vectorized sums
  fastmath) FP="-O3 -march=native -ffast-math -fopenmp" ;;           # deliberately reordered (not a valid build)
  *) echo "unknown variant $V"; exit 1 ;;
esac

INC="-I $ROOT/.local/include -I $CODE -I $CODE/simde -I $BUILD/carma/include -I /usr/include/hdf5/serial"
DEFS="-DHAVE_INLINE -DGSLLIB -DLOG_USE_COLOR -DHDF5LIB"
PYINC="$(python3 -m pybind11 --includes) -I $(python3 -c "import numpy;print(numpy.get_include())")"

CSRC="cfastpt/cfastpt.c cfastpt/utils_complex_cfastpt.c cfastpt/utils_cfastpt.c
cosmolike/basics.c cosmolike/bias.c cosmolike/baryons.c cosmolike/cosmo3D.c cosmolike/cosmo2D.c
cosmolike/cosmo2D_scuts.c cosmolike/halo.c cosmolike/IA.c cosmolike/radial_weights.c
cosmolike/redshift_spline.c cosmolike/structs.c
cosmolike/covariances/nonlimber_cov.c cosmolike/covariances/ia_cov.c cosmolike/covariances/fftlog_cov.c
cosmolike/covariances/spectra_cov.c cosmolike/covariances/gaussian_cov.c cosmolike/covariances/assembly_cov.c
cosmolike/covariances/halo_cov.c cosmolike/covariances/perturbation_cov.c cosmolike/covariances/non_gaussian_cov.c
cosmolike/covariances/ssc_cov.c cosmolike/covariances/operators_cov.c cosmolike/covariances/mask_cov.c
cosmolike/pt_cfastpt.c log.c/src/log.c"
CPPSRC="cosmolike/generic_interface.cpp cosmolike/cosmo2D_wrapper.cpp cosmolike/cosmo2D_scuts_wrapper.cpp
cosmolike/halo_wrapper.cpp cosmolike/covariances/generic_interface_cov.cpp
cosmolike/covariances/matrix_interface_cov.cpp cosmolike/covariances/components_interface_cov.cpp
cosmolike/covariances/production_interface_cov.cpp cosmolike/covariances/python_components_cov.cpp
cosmolike/covariances/components_wrapper_cov.cpp cosmolike/covariances/covariance_wrapper_cov.cpp"

pids=()
for f in $CSRC; do
  gcc -std=gnu99 $FP $INC $DEFS -fPIC -c "$CODE/$f" -o "$(basename "${f%.c}").o" &
  pids+=($!)
  if (( ${#pids[@]} >= 6 )); then wait "${pids[0]}"; pids=("${pids[@]:1}"); fi
done
for f in $CPPSRC; do
  g++ -std=c++20 $FP $INC $DEFS -DARMA -DARMA_DONT_PRINT_FAST_MATH_WARNING -DPYBIND11 $PYINC -fPIC -c "$CODE/$f" -o "$(basename "${f%.cpp}").o" &
  pids+=($!)
  if (( ${#pids[@]} >= 6 )); then wait "${pids[0]}"; pids=("${pids[@]:1}"); fi
done
for p in "${pids[@]}"; do wait "$p"; done

g++ -std=c++20 $FP $INC $DEFS -DARMA -DARMA_DONT_PRINT_FAST_MATH_WARNING -DPYBIND11 $PYINC -DCOBAYA_SAMPLER \
  -shared -fPIC -o cosmolike_roman_real_interface.so *.o "$CHECKOUTS/cocoa_roman_real/interface/interface.cpp" \
  -Wl,-rpath,'$ORIGIN' -L$ROOT/.local/lib -Wl,-rpath,$ROOT/.local/lib -L/usr/lib -Wl,-rpath,/usr/lib -ldl -llapack -lblas -larpack -larmadillo -lgsl -lgslcblas -lfftw3 \
  -lspdlog -lfmt -L/usr/lib/x86_64-linux-gnu/hdf5/serial -lhdf5 -lm
rm -f ./*.o
echo "built $OUT/cosmolike_roman_real_interface.so"
