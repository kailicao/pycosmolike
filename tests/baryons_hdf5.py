"""The baryonic scenarios read from the HDF5 library (`init_baryons_contamination(sim, allsims)`), C against Python.

The two-string overload of `init_baryons_contamination` loads scenario `<group>-<tag>` from the library file
(`cosmolike/baryons.c`, `init_baryons_from_hdf5_file`; in the translation, through `legacy/hdf5.py` and h5py). The
compiled-in scenarios were compared with the C on Nov 14, 2026 (results.md); this script runs the library's path.

For the interface given, the likelihood's initialize() for 3x2pt, the scenario loaded before the point is set, then the
masked data vector at DC1's maximum-likelihood point. One scenario a process: Neither a scenario's loading nor the same
cosmology set again redraws a cache key (`cosmolike/baryons.c`, suspected bug 3 on the documentation site), so a second
scenario in the same process would return the first one's vector. Writes `<out>/<interface>_<scenario>.npy`.

Usage: python baryons_hdf5.py <dataset folder> <params.json> <camb.npz> <library.h5> <out folder> <interface>
       <scenario>
(interface as driver.load takes it: "py" or "c:<variant>"; a scenario as the likelihood's which_bsims_add_on_dv
names it, such as antilles-2)
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import driver  # noqa: E402


def main(folder, par_file, camb_npz, library, out, which, scenario):
    os.makedirs(out, exist_ok=True)
    p = json.load(open(par_file))
    tag = which.replace(":", "-")
    ci = driver.load(which)
    ds = driver.read_dataset(folder, "dc1.dataset")
    t0 = time.time()
    driver.initialize(ci, ds)
    ci.init_baryons_contamination(scenario, library)
    driver.set_params(ci, camb_npz, p)
    dv = np.array(ci.compute_data_vector_masked())
    np.save(os.path.join(out, f"{tag}_{scenario}.npy"), dv)
    print(f"{which} {scenario}: {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:8])
