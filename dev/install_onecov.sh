#!/usr/bin/env bash
# OneCovariance (Reischke et al. 2025) in an environment of its own, for dev/onecov_check.py
# (docs/checks/independent.md), built with the system's g++ and GSL. For the check only: OneCovariance's repository
# states no license, so it is run and compared, and nothing of it enters pycosmolike.
# Usage: bash dev/install_onecov.sh <OneCovariance's clone> <environment folder> [python]
#   <OneCovariance's clone>   its repository, checked out at the commit of the check, 1eb8175 (Nov 4, 2026); another
#                             commit is installed with a warning
#   <environment folder>      the venv to make (kept if it is there)
#   [python]                  a Python 3.12 (default: python3.12): OneCovariance's README warns of pybind11 with 3.13
# The packages are not pinned (they were not on Dec 17, 2026): The last line prints the versions installed.
set -euo pipefail
C=$(realpath "$1"); E=$(realpath -m "$2"); PY=${3:-python3.12}
export PIP_NO_CACHE_DIR=1 CC=gcc CXX=g++
export PATH=/usr/bin:$PATH
case "$(git -C "$C" rev-parse HEAD)" in
    1eb8175*) ;;
    *) echo "warning: the clone is not at 1eb8175, the commit of the check" ;;
esac
[ -d "$E" ] || "$PY" -m venv "$E"
P="$E/bin/python"
"$P" -m pip install -q --upgrade pip setuptools wheel pybind11
"$P" -m pip install -q numpy scipy astropy healpy pyyaml future wget matplotlib hmf camb mpmath pyccl
(cd "$C" && "$P" -m pip install -q .)
"$P" -c "import levin, numpy, scipy, camb, hmf; print('levin ok', numpy.__version__, scipy.__version__, camb.__version__, hmf.__version__)"
