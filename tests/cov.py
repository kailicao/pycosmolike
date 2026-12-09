"""The covariance from the class (Covariance) against a reference archive, bit for bit.

Usage: python cov.py <repo> <out.npz> <ref.npz>   (from the repository's tests/; the inputs' folder in
PYCOSMOLIKE_DATA)
COV_LOW=1 selects the coarse accuracy (pycosmolike.forecast.LOW_ACCURACY); COV_MODEL=1 builds the forecast's survey
as a Model (pycosmolike.forecast.covariance_from_forecast).
"""
import json
import os
import sys
import time

import numpy as np

repo, out, ref = sys.argv[1:4]
sys.path.insert(0, repo)
from pycosmolike.covariance import Covariance  # noqa: E402
from pycosmolike.forecast import covariance_from_forecast, roman_dc1_settings  # noqa: E402

B = os.environ["PYCOSMOLIKE_DATA"]
s = roman_dc1_settings(json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json"))),
                       low=bool(os.environ.get("COV_LOW")))
t0 = time.time()
cov = covariance_from_forecast(s, B) if os.environ.get("COV_MODEL") else Covariance(s, B)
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
