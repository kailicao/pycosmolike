"""Run CAMB once and save the inputs of set_cosmology, for the C and the Python alike.

The run is the package's `pycosmolike.cosmology.camb_run.likelihood_tables`. The grids and unit conversions are
those of cocoa_roman_real's likelihood
(_cosmolike_prototype_base.py: initialize, set_cosmo_related,
get_neutrino_inputs) at accuracyboost = 1; the CAMB settings are the data
challenge's (EXAMPLE_MCMC.yaml, theory.camb.extra_args), called as the Fisher
paper's Provider does (cpip-fisher-2025, cocoa_dvcalc.py). Both codes then read
the same arrays, so a C-Python difference cannot come from CAMB.

With pycosmolike's `cosmolike_version` "dc1" (PYCOSMOLIKE_VERSION=dc1; `pycosmolike/support/settings.py`), the grids,
growth factor and inputs are instead those of the June 2025 likelihoods (cocoa_roman_real 8a13be5 and
cocoa_roman_fourier 407a35a, _cosmolike_prototype_base.py: initialize, set_cosmo_related, at accuracyboost 1),
which differ between real and Fourier space: G at k = 0.0005/Mpc on the z_2D grid, normalized at its last node,
and no separate cb spectrum (lnP_linear_cb = lnP_linear). The 2025 z_1D grid repeats z = 3.0, which the 2025
code accepted and today's interface refuses; it is kept, and "dc1" accepts it as the 2025 code did. The 2025
runs used CAMB 1.5.9: "dc1" warns once if the CAMB imported is another version.

Usage: python camb_inputs.py <params.json> <out.npz> [kmax_boltzmann] [real|fourier]
(the last argument matters only under "dc1"; default real)
"""
import json
import os
import sys
import warnings

import camb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # this repository
from pycosmolike.cosmology.camb_run import likelihood_tables  # noqa: E402
from pycosmolike.support import settings  # noqa: E402

DC1_CAMB = "1.5.9"
_warned = False


def check_camb_version():
    """Under "dc1", warn once if the CAMB imported is not the 2025 runs' 1.5.9."""
    global _warned
    if settings.is_dc1() and camb.__version__ != DC1_CAMB and not _warned:
        warnings.warn(f"cosmolike_version dc1: CAMB {camb.__version__} imported; the 2025 runs used CAMB "
                      f"{DC1_CAMB}", stacklevel=2)
        _warned = True


def main(par_file, out_file, kmax_boltzmann=5.0, space="real"):
    """Run CAMB at the parameters of a JSON file (`pycosmolike.cosmology.camb_run.likelihood_tables`); save an NPZ."""
    check_camb_version()
    tables = likelihood_tables(json.load(open(par_file)), kmax_boltzmann, space)
    np.savez(out_file, **tables)
    print(f"saved {out_file}: sigma8 = {tables['sigma8']:.6f}, omnuh2 = {tables['omegan2']:.6g}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(float(a) for a in sys.argv[3:4]), *sys.argv[4:5])
