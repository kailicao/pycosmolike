"""Where the steady-state vector's time goes, by compiled kernel: every Numba dispatcher that the package's modules
hold as an attribute is wrapped with a timer (calls from Python only; a kernel called by another kernel counts
inside it), then N forced vectors run through the new classes (real space, DC1 at the Fisher paper's
maximum-likelihood point). Needs the challenge's dataset (dc1_real/) and the saved CAMB tables
(camb_dc1_real_ml.npz, from tests/camb_inputs.py) in the build folder.

Usage: python kernel_times.py <repo> <out.txt> [rounds]
"""
import collections
import json
import os
import sys
import time

import numpy as np

repo, out = sys.argv[1:3]
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 10
sys.path.insert(0, os.path.join(repo, "tests"))
sys.path.insert(0, repo)
import driver  # noqa: E402
from numba.core.dispatcher import Dispatcher  # noqa: E402

B = driver.BUILD  # tests/driver.py: PYCOSMOLIKE_BUILD, or build/ beside the checkouts
FOLDER, DATASET = os.path.join(B, "dc1_real"), "dc1.dataset"
CAMB = os.path.join(B, "camb_dc1_real_ml.npz")
PARAMS = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))

from pycosmolike.config import Config  # noqa: E402
from pycosmolike.likelihood import Likelihood  # noqa: E402
from pycosmolike.model import Model  # noqa: E402

cfg = Config.from_dataset(FOLDER, DATASET)
model = Model.from_config(cfg)
like = Likelihood.from_config(cfg, model.layout)
tables = dict(np.load(CAMB))


def point(force):
    model.update(PARAMS, tables, force=force)
    return model.compute_data_vector(like.mask)


point(False)
point(True)
T, N = collections.Counter(), collections.Counter()
depth = [0]


def wrap(name, f):
    def g(*a, **k):
        t = time.perf_counter()
        depth[0] += 1
        try:
            return f(*a, **k)
        finally:
            depth[0] -= 1
            if depth[0] == 0:
                T[name] += time.perf_counter() - t
            N[name] += 1
    return g


for m in list(sys.modules.values()):
    n = getattr(m, "__name__", "")
    if not n.startswith("pycosmolike"):
        continue
    for k, v in list(vars(m).items()):
        if isinstance(v, Dispatcher):
            setattr(m, k, wrap(f"{v.py_func.__module__.replace('pycosmolike.', '')}.{v.py_func.__name__}", v))
t0 = time.perf_counter()
for _ in range(rounds):
    point(True)
total = time.perf_counter() - t0
lines = [f"{rounds} forced vectors, {total/rounds:.4f} s each (with the timers); in compiled kernels "
         f"{sum(T.values())/rounds:.4f} s each"]
for name, t in T.most_common():
    lines.append(f"{t/rounds*1e3:8.2f} ms  {100*t/total:5.1f}%  {N[name]/rounds:8.1f} calls  {name}")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines[:40]))
