"""Profile the steady-state real-space vector of the legacy path (cProfile over N forced rounds), with
the dataset and CAMB tables of kernel_times.py.

Usage: python profile_legacy.py <repo> <out.txt> [rounds]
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
import driver  # noqa: E402
from pycosmolike.legacy.cosmolike import generic_interface as gi  # noqa: E402

B = driver.BUILD
CAMB = os.path.join(B, "camb_dc1_real_ml.npz")
PARAMS = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))
ci = driver.load("py")
driver.initialize(ci, driver.read_dataset(os.path.join(B, "dc1_real"), "dc1.dataset"))


def point(force):
    gi.force_cache_update_test = int(force)
    driver.set_params(ci, CAMB, PARAMS)
    gi.force_cache_update_test = 0
    return np.array(ci.compute_data_vector_masked())


point(False)
pr = cProfile.Profile()
pr.enable()
for _ in range(rounds):
    point(True)
pr.disable()
s = io.StringIO()
pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(45)
s.write("\n\n==== cumulative\n")
pstats.Stats(pr, stream=s).sort_stats("cumulative").print_stats(60)
open(out, "w").write(s.getvalue())
print("written", out)
