"""Save the arguments of one kernel call inside a covariance run, then stop: for trials of that kernel on the run's
own arrays. Usage, from pycosmolike's tests folder:
  python cov_capture.py params/dc1_real_ml.json <module under covariances> <function> <out.npz> [call number]
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())
import cov_run  # noqa: E402

cov_run.driver.load("py")
import importlib  # noqa: E402

module = importlib.import_module("pycosmolike.legacy.cosmolike.covariances." + sys.argv[2])
f = getattr(module, sys.argv[3])
want = int(sys.argv[5]) if len(sys.argv) > 5 else 1
seen = [0]


def g(*a, **k):
    seen[0] += 1
    if seen[0] < want:
        return f(*a, **k)
    np.savez(sys.argv[4], **{f"arg{i:02d}": np.asarray(x) for i, x in enumerate(a)})
    print("saved", [(np.asarray(x).shape, np.asarray(x).dtype.str) for x in a], flush=True)
    os._exit(0)


setattr(module, sys.argv[3], g)
cov_run.main("py", sys.argv[1], os.devnull)
