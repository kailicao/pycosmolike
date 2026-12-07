"""A covariance computed after `activate()` re-set its model up: a data-vector model A, then the forecast's covariance
(whose model supersedes A), then `A.activate()` and a vector (which supersedes the forecast's model), then
`cov.compute()`, which must re-activate its model and give the reference covariance bit for bit; last, A activated
again must give its vector bit for bit. The reference is the covariance at low accuracy (tests/oo_cov.py's archive).

Usage: python cov_after_activate.py <repo> <out.npz> <ref.npz>   (run with COV_LOW=1, from the repository's tests/)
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
from pycosmolike.config import Config  # noqa: E402
from pycosmolike.forecast import covariance_from_forecast  # noqa: E402
from pycosmolike.likelihood import Likelihood  # noqa: E402
from pycosmolike.model import Model  # noqa: E402

B = driver.BUILD
P = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))
cfg = Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset")
A = Model.from_config(cfg)
like = Likelihood.from_config(cfg, A.layout)
A.update(P, dict(np.load(os.path.join(B, "camb_dc1_real_ml.npz"))))
dv = A.compute_data_vector(like.mask)
ok = True
cov = covariance_from_forecast(cov_run.settings_dc1(P), driver.BUILD)
print("forecast model active:", cov.model.is_active(), "; A active:", A.is_active(), flush=True)
A.activate()
same = np.array_equal(A.compute_data_vector(like.mask).view(np.uint64), dv.view(np.uint64))
ok &= same and not cov.model.is_active()
print("A after activate bit for bit:", same, "; forecast model active:", cov.model.is_active(), flush=True)
t0 = time.time()
res = cov.compute()
arrays = {k: np.asarray(v) for k, v in res.items() if isinstance(v, np.ndarray)}
np.savez(out, **arrays)
r = np.load(ref)
bad = [k for k in sorted(set(arrays) | set(r.files))
       if k not in arrays or k not in r.files or not (arrays[k].shape == r[k].shape and
                                                      np.array_equal(arrays[k], r[k], equal_nan=True))]
ok &= not bad
print(f"Covariance after activate(): {time.time()-t0:.1f} s, {len(arrays)} arrays; "
      + ("ALL IDENTICAL" if not bad else f"DIFFERENT: {bad}"), "; forecast model active:", cov.model.is_active(),
      flush=True)
try:
    A.compute_data_vector(like.mask)
    print("A did not raise: FAILED")
    ok = False
except RuntimeError:
    print("A raises while superseded: ok")
A.activate()
same = np.array_equal(A.compute_data_vector(like.mask).view(np.uint64), dv.view(np.uint64))
ok &= same
print("A after the covariance and activate, bit for bit:", same)
print("PASS" if ok else "FAILED", flush=True)
os._exit(0 if ok else 1)
