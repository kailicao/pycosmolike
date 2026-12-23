#!/usr/bin/env bash
# The C at the core's newest commit (or any other) against the commit these comparisons were made on: the C module
# built from fresh checkouts of cocoa-cosmolike-core and cocoa_roman_real, its real-space data vector at DC1's
# maximum-likelihood point and its covariance (the forecast's, low accuracy unless `full`) at the nine points of
# tests/cov_points.py, each compared with the same runs of a reference folder (this script's work folder for the
# mapped commit, or the archives of tests/cov_points.py there).
#
# Usage, from the repository's top folder:
#   bash tools/core_newest.sh <work folder> <core> <roman> [<reference work folder>] [full]
#     <core>, <roman>: a branch, tag, or commit of the repository on GitHub (CosmoLike/cocoa-cosmolike-core,
#       CosmoLike/cocoa_roman_real; "HEAD" for the newest), or "local:<checkout>" to export a checkout on this
#       computer at its HEAD (to run the reference, or to test the script without the network).
#     <work folder>: new; it gets checkouts/, build/ (links to the shared build folder's libraries and data, the C
#       module in build/c-default/), and results/ (vector.npy, the covariance archives, logs, compare.md).
# Environment: PYCOSMOLIKE_BUILD, the shared build folder (tests/README.md, What they need); JOBS, the processes run
# at once (default 4; each takes one thread and under 2 GB). The runs use the `python` on the path, with numpy, numba,
# and, for the covariance's points, camb and getdist (from the shared folder's pylib/ where it has one).
# Example (the newest commits against the mapped one, about 40 minutes on 4 cores):
#   bash tools/core_newest.sh /scratch/ref local:../cocoa-cosmolike-core local:../cocoa_roman_real
#   bash tools/core_newest.sh /scratch/newest HEAD HEAD /scratch/ref
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
W="$(realpath -m "$1")"; CORE="$2"; ROMAN="$3"; REF="${4:-}"; LEVEL="${5:-low}"
[ "$REF" = full ] && { REF=""; LEVEL=full; }
SHARED="$(realpath "${PYCOSMOLIKE_BUILD:?the shared build folder}")"
if [ -n "$REF" ]; then
  REF="$(realpath "$REF")"
  [ -d "$REF/results" ] || { echo "$REF/results is not there: give a finished work folder"; exit 1; }
fi
JOBS="${JOBS:-4}"
[ -e "$W" ] && { echo "$W exists: give a new folder"; exit 1; }
mkdir -p "$W/checkouts" "$W/build/root" "$W/results"

clone() {  # clone <name> <ref> [paths...]: a checkout of the paths (all if none) at <ref>
  local name=$1 ref=$2; shift 2
  local dest="$W/checkouts/$name" src
  if [[ "$ref" == local:* ]]; then  # an export of the checkout's HEAD: nothing is written in the checkout
    src="$(realpath "${ref#local:}")"
    mkdir -p "$dest"
    git -C "$src" archive HEAD -- "$@" | tar -x -C "$dest"
    echo "$name: $(git -C "$src" log -1 --format='%H %cs %s') (local)" >> "$W/results/commits.txt"
  else
    git clone --quiet --filter=blob:none --no-checkout "https://github.com/CosmoLike/$name.git" "$dest"
    [ $# -gt 0 ] && git -C "$dest" sparse-checkout set "$@"
    git -C "$dest" checkout --quiet "$ref"
    echo "$name: $(git -C "$dest" log -1 --format='%H %cs %s')" >> "$W/results/commits.txt"
  fi
}
clone cocoa-cosmolike-core "$CORE"
clone cocoa_roman_real "$ROMAN" interface covariance likelihood
cat "$W/results/commits.txt"

# The build folder: the shared one's libraries, headers, and data, its own C module.
for d in carma simde pylib dc1_real camb_dc1_real_ml.npz; do
  if [ -e "$SHARED/$d" ]; then ln -s "$SHARED/$d" "$W/build/$d"; fi
done
# The computer's compilers and libraries (the shared folder's env.sh, which may name its own folder as HERE).
[ -f "$SHARED/env.sh" ] && printf 'HERE=%s\n. %s/env.sh\n' "$SHARED" "$SHARED" > "$W/build/env.sh"
ln -s "$SHARED/root/.local" "$W/build/root/.local"
export PYCOSMOLIKE_CHECKOUTS="$W/checkouts" PYCOSMOLIKE_BUILD="$W/build"
bash "$REPO/tools/c-builds/build_c.sh" default > "$W/results/build.log" 2>&1
echo "built: $(tail -1 "$W/results/build.log")"

# The runs, one thread each.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$REPO/tests"
low=""; if [ "$LEVEL" = low ]; then low=1; fi
points="$(python cov_points.py --list)"
failed=0
{
  # The C module ends its process with a segmentation fault after the vector is saved (tools/README.md,
  # check_legacy.sh), so the vector's exit code is not counted.
  echo "python driver.py c:default $W/build/dc1_real dc1.dataset params/dc1_real_ml.json $W/build/camb_dc1_real_ml.npz $W/results/vector.npy > $W/results/vector.log 2>&1 || true"
  for p in $points; do
    echo "COV_LOW=$low python cov_points.py run c:default $p $W/results > $W/results/$p.log 2>&1"
  done
} | xargs -P "$JOBS" -I{} bash -c "{}" || failed=1
[ -f "$W/results/vector.npy" ] || { echo "no data vector: see $W/results/vector.log"; failed=1; }
for p in $points; do
  [ -f "$W/results/$p.npz" ] || { echo "no covariance at $p: see $W/results/$p.log"; failed=1; }
done
[ "$failed" = 0 ] || exit 1
ls "$W"/results/*.npz | wc -l | sed 's/^/covariance archives: /'

if [ -n "$REF" ]; then
  incomplete=0  # A result missing or not finite; how large the differences are is for the reader to judge.
  {
    set +e  # Both comparisons are made, whichever fails.
    echo "# The C at $(cut -c1-70 "$W/results/commits.txt" | tr '\n' ';') against $REF"
    echo
    echo "## The real-space data vector at DC1's maximum-likelihood point"
    echo
    python compare.py "$REF/results/vector.npy" "$W/results/vector.npy" "$W/build/dc1_real/dc1.mask" "newest against reference" || incomplete=1
    echo
    echo "## The covariance at the nine points ($LEVEL accuracy)"
    echo
    python cov_points.py compare "$REF/results" "$W/results" || incomplete=1
    set -e
  } > "$W/results/compare.md" 2>&1
  echo "written: $W/results/compare.md"
  [ "$incomplete" = 0 ] || { echo "a result is missing or not finite: see that file"; exit 1; }
fi
