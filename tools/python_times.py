"""Where the new classes' own Python spends its time in a steady-state vector, the compiled kernels set apart:
cProfile over N forced vectors with every Numba dispatcher wrapped in a Python function (named "kernel"), so that
a function's internal time no longer holds the kernels it calls.

Needs dc1_real/ and camb_dc1_real_ml.npz in the build folder, as kernel_times.py.

Usage: python python_times.py <repo> <out.txt> [rounds]
"""
import cProfile
import io
import json
import os
import pstats
import sys

import numpy as np

repo, out = sys.argv[1:3]
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 10
sys.path.insert(0, os.path.join(repo, "tests"))
sys.path.insert(0, repo)
from driver import BUILD as B  # noqa: E402  (PYCOSMOLIKE_BUILD, or build/ beside the checkouts)
from numba.core.dispatcher import Dispatcher  # noqa: E402
from pycosmolike.config import Config  # noqa: E402
from pycosmolike.likelihood import Likelihood  # noqa: E402
from pycosmolike.model import Model  # noqa: E402

cfg = Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset")
m = Model.from_config(cfg)
like = Likelihood.from_config(cfg, m.layout)
tables = dict(np.load(os.path.join(B, "camb_dc1_real_ml.npz")))
params = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))
m.update(params, tables)
m.compute_data_vector(like.mask)
m.update(params, tables, force=True)
m.compute_data_vector(like.mask)


def wrap(f):
    def kernel(*a, **k):
        return f(*a, **k)
    return kernel


for mod in list(sys.modules.values()):
    if getattr(mod, "__name__", "").startswith("pycosmolike"):
        for k, v in list(vars(mod).items()):
            if isinstance(v, Dispatcher):
                setattr(mod, k, wrap(v))
pr = cProfile.Profile()
pr.enable()
for _ in range(rounds):
    m.update(params, tables, force=True)
    m.compute_data_vector(like.mask)
pr.disable()
s = io.StringIO()
st = pstats.Stats(pr, stream=s)
st.sort_stats("tottime").print_stats(40)
text = s.getvalue().replace(repo + "/pycosmolike/", "")
open(out, "w").write(text)
print(text[:6000])
