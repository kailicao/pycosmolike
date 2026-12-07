"""Profile the steady-state real-space vector of the new classes (cProfile over N forced rounds).

Needs dc1_real/ and camb_dc1_real_ml.npz in the build folder, as kernel_times.py.

Usage: python profile_steady.py <repo> <out.txt> [rounds]
"""
import cProfile
import io
import json
import os
import pstats
import sys

import numpy as np

repo, out = sys.argv[1:3]
rounds = int(sys.argv[3]) if len(sys.argv) > 3 else 5
sys.path.insert(0, os.path.join(repo, "tests"))
sys.path.insert(0, repo)
from driver import BUILD as B  # noqa: E402  (PYCOSMOLIKE_BUILD, or build/ beside the checkouts)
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
pr = cProfile.Profile()
pr.enable()
for _ in range(rounds):
    m.update(params, tables, force=True)
    m.compute_data_vector(like.mask)
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(45)
s.write("\n\n==== cumulative\n")
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(60)
open(out, "w").write(s.getvalue())
print("written", out)
