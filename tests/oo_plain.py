"""The real-space vector with the plain loops (accel.USE_NUMBA False) at LMAX = 3000, legacy or new classes, so
that the new classes' plain paths are checked against the legacy plain paths.

Usage: python oo_plain.py <repo> legacy|model <out.npy> [ref.npy]
"""
import json
import os
import sys
import time

import numpy as np

repo, which, out = sys.argv[1:4]
ref = sys.argv[4] if len(sys.argv) > 4 else None
sys.path.insert(0, os.path.join(repo, "tests"))
sys.path.insert(0, repo)
import driver  # noqa: E402
from pycosmolike.legacy import accel  # noqa: E402
accel.USE_NUMBA = False
B = os.environ["PYCOSMOLIKE_BUILD"]
FOLDER, CAMB = os.path.join(B, "dc1_real"), os.path.join(B, "camb_dc1_real_ml.npz")
PARAMS = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))
PARAMS.update({f"roman_PM{i}": 0.1*i for i in range(1, 9)})
t0 = time.time()
if which == "legacy":
    ci = driver.load("py")
    driver.initialize(ci, driver.read_dataset(FOLDER, "dc1.dataset"), lmax=3000)
    driver.set_params(ci, CAMB, PARAMS)
    from pycosmolike.legacy.cosmolike import generic_interface as gi
    gi.PointMass.get_instance().set_pm_vector(np.array([PARAMS[f"roman_PM{i}"] for i in range(1, 9)]))
    dv = np.array(ci.compute_data_vector_masked())
else:
    from pycosmolike.config import Config
    from pycosmolike.likelihood import Likelihood
    from pycosmolike.model import Model
    cfg = Config.from_dataset(FOLDER, "dc1.dataset", accuracy={"lmax": 3000})
    m = Model.from_config(cfg)
    like = Likelihood.from_config(cfg, m.layout)
    like.apply()
    m.update(PARAMS, dict(np.load(CAMB)))
    dv = m.compute_data_vector(like.mask)
np.save(out, dv)
line = f"{which} plain LMAX 3000: {time.time()-t0:.1f} s"
if ref:
    r = np.load(ref)
    line += "; IDENTICAL" if np.array_equal(r.view(np.uint64), dv.view(np.uint64)) else "; DIFFERENT"
print(line, flush=True)
