"""The real-space vector with the plain loops (accel.USE_NUMBA False) at LMAX = 3000, the point masses set, through
the translation's interface, so that the plain loops can be checked against the compiled kernels' vector (the same
call with USE_NUMBA left on, saved as the reference) or against another tree's plain loops, bit for bit. Needs
dc1_real/ and camb_dc1_real_ml.npz in the build folder, as kernel_times.py.

Usage: python plain_check.py <repo> <out.npy> [ref.npy] [kernels]   ("kernels": leave the kernels on)
"""
import json
import os
import sys
import time

import numpy as np

repo, out = sys.argv[1:3]
ref = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "kernels" else None
plain = "kernels" not in sys.argv[3:]
sys.path.insert(0, os.path.join(repo, "tests"))
sys.path.insert(0, repo)
import driver  # noqa: E402
from pycosmolike.legacy import accel  # noqa: E402
accel.USE_NUMBA = not plain
B = driver.BUILD
FOLDER, CAMB = os.path.join(B, "dc1_real"), os.path.join(B, "camb_dc1_real_ml.npz")
PARAMS = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))
PARAMS.update({f"roman_PM{i}": 0.1*i for i in range(1, 9)})
t0 = time.time()
ci = driver.load("py")
driver.initialize(ci, driver.read_dataset(FOLDER, "dc1.dataset"), lmax=3000)
driver.set_params(ci, CAMB, PARAMS)
from pycosmolike.legacy.cosmolike import generic_interface as gi  # noqa: E402
gi.PointMass.get_instance().set_pm_vector(np.array([PARAMS[f"roman_PM{i}"] for i in range(1, 9)]))
dv = np.array(ci.compute_data_vector_masked())
np.save(out, dv)
line = f"{'plain loops' if plain else 'kernels'}, LMAX 3000: {time.time()-t0:.1f} s"
if ref:
    r = np.load(ref)
    line += "; IDENTICAL" if np.array_equal(r.view(np.uint64), dv.view(np.uint64)) else "; DIFFERENT"
print(line, flush=True)
