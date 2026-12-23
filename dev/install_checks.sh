#!/usr/bin/env bash
# What the independent checks of Dec 17, 2026 installed and fetched (docs/checks/independent.md), made again in one
# folder: the check environment (pyccl for dev/ccl_check.py, healpy and healsparse for dev/roman_footprint.py, Cobaya
# and GetDist), CoCoA's two Cobaya blocks at their commits (the baryonic-feedback models and its EuclidEmulator2), the
# Roman footprint maps, and DC1's files on roman_real's emulator branch. OneCovariance has a script of its own
# (dev/install_onecov.sh). For the checks only: Nothing of these enters pycosmolike.
# Usage: bash dev/install_checks.sh <folder> [python] [roman_real's likelihood folder]
#   <folder>   where everything goes (envs/checks, bfmt, ee2-vm, roman_footprint, dc1_emulator_data)
#   [python]   the Python the environment is made over, with NumPy, SciPy, Numba, and CAMB (default: python3)
#   [roman_real's likelihood folder]   linked into Cobaya's likelihoods as roman_real, so that Cobaya finds CoCoA's
#              Roman likelihood (left out: no link)
# Run where the network is reached; about 10 minutes. The versions and commits are those of Dec 17, 2026.
set -euo pipefail
O=$(realpath -m "$1"); PY=${2:-python3}; LIKE=${3:-}
export PIP_NO_CACHE_DIR=1
mkdir -p "$O"; cd "$O"

# The check environment: a venv over the given Python, whose packages it sees.
[ -d envs/checks ] || "$PY" -m venv --system-site-packages envs/checks
envs/checks/bin/python -m pip install -q pyccl==3.3.6 healpy==1.20.1 healsparse==1.16.0 h5py==3.16.0 astropy==8.0.3 \
    cobaya==3.6.2 pyspk==2.0.1 getdist==1.7.7
if [ -n "$LIKE" ]; then
    SITE=$(envs/checks/bin/python -c "import cobaya, os; print(os.path.dirname(cobaya.__file__))")
    ln -sfn "$(realpath "$LIKE")" "$SITE/likelihoods/roman_real"
fi

# CoCoA's baryonic-feedback block (no license file) at its commit of Sep 22, 2026.
[ -d bfmt ] || git clone --quiet https://github.com/CosmoLike/cocoa_baryonic_feedback_models_theory.git bfmt
git -C bfmt checkout --quiet 4688034d3f41632854c6c52820f7699fd6b32426

# CoCoA's EuclidEmulator2 fork (GPL-3.0), at the commit CoCoA pins, built with the system's compilers.
[ -d ee2-vm ] || git clone --quiet https://github.com/vivianmiranda/EuclidEmulator2.git ee2-vm
git -C ee2-vm checkout --quiet 77084311ef6ce94b44f731281b157be75260c8ad
(cd ee2-vm && PATH=/usr/bin:$PATH CC=gcc CXX=g++ "$O/envs/checks/bin/python" -m pip install -q .)

# The Roman footprint (STScI's roman_notebooks, BSD-3-Clause): the HLWAS maps in F158 and the repository's license.
mkdir -p roman_footprint
for f in map_HLWAS-medium_F158.hsp map_HLWAS-all_F158.hsp; do
    curl -sS -L -A generic-client -o "roman_footprint/$f" \
        "https://raw.githubusercontent.com/spacetelescope/roman_notebooks/main/notebooks/footprint_visualization/aux_data/$f"
done
curl -sS -A generic-client -o roman_footprint/LICENSE \
    https://raw.githubusercontent.com/spacetelescope/roman_notebooks/main/LICENSE

# DC1's files on roman_real's dc1_emulator branch (equal, byte for byte, to the ones pycosmolike reads).
mkdir -p dc1_emulator_data
for f in challenge1.dataset challenge1.modelvector challenge1.nz challenge1_ones.dataset cov_dc1 dc1_challenge1.mask; do
    curl -sS -A generic-client -o "dc1_emulator_data/$f" \
        "https://raw.githubusercontent.com/CosmoLike/cocoa_roman_real/508a518435ec5ac8eeec7f734a7f5eb92d091bc8/data/$f"
done
