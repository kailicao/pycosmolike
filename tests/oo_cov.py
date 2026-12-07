"""The covariance from the new class (Covariance) against tests/cov_run.py's legacy path, bit for bit, at COV_LOW.

Usage: python oo_cov.py <repo> <out.npz> <ref.npz>   (run with COV_LOW=1, from the repository's tests/)
COV_MODEL=1 builds the forecast's survey as a Model (pycosmolike.forecast.covariance_from_forecast).
"""
import json
import os
import sys
import time

import numpy as np

repo, out, ref = sys.argv[1:4]
sys.path.insert(0, os.path.join(repo, "tests"))
sys.path.insert(0, repo)
import cov_run  # noqa: E402
import driver  # noqa: E402
from pycosmolike.covariance import Covariance  # noqa: E402
from pycosmolike.forecast import covariance_from_forecast  # noqa: E402

s = cov_run.settings_dc1(json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json"))))
t0 = time.time()
cov = covariance_from_forecast(s, driver.BUILD) if os.environ.get("COV_MODEL") else Covariance(s, driver.BUILD)
res = cov.compute()
arrays = {k: np.asarray(v) for k, v in res.items() if isinstance(v, np.ndarray)}
np.savez(out, **arrays)
r = np.load(ref)
bad = [k for k in sorted(set(arrays) | set(r.files))
       if k not in arrays or k not in r.files or not (arrays[k].shape == r[k].shape and
                                                      np.array_equal(arrays[k], r[k], equal_nan=True))]
print(f"Covariance: {time.time()-t0:.1f} s, {len(arrays)} arrays; "
      + ("ALL IDENTICAL" if not bad else f"DIFFERENT: {bad}"), flush=True)
os._exit(0)
