"""The driver for a design of points (`pycosmolike/design.py`), on DC1's real-space model (about a minute; the inputs'
folder in PYCOSMOLIKE_DATA).

1. `latin_hypercube`: reproducible from its seed, inside its bounds, one point in each stratum of every parameter.
2. `run_design` on four points in (Omega_m, A_s), in two parts as two processes would run them: every archive written,
   a second call computes nothing, an archive removed (a cut run) is the only one computed again, and each vector is
   the one a direct `Model.update` gives, bit for bit; `read_design` returns them in the points' order.
3. A folder that holds another design is refused.

Usage: python design.py <scratch folder>
"""
import json
import os
import shutil
import sys

import numpy as np

from pycosmolike import Config, Model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.design import latin_hypercube, read_design, run_design

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
out = os.path.join(sys.argv[1], "design")
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


# 1.
bounds = {"omegam": (0.28, 0.36), "As_1e9": (1.9, 2.3)}
a = latin_hypercube(bounds, 4, seed=7)
check("latin_hypercube: reproducible", a == latin_hypercube(bounds, 4, seed=7))
ok = True
for name, (low, high) in bounds.items():
    strata = sorted(int((p[name] - low)/(high - low)*4) for p in a)
    ok &= strata == [0, 1, 2, 3]
check("latin_hypercube: one point in each stratum, inside the bounds", ok)

# 2.
if os.path.exists(out):
    shutil.rmtree(out)
cfg = Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset")
model = Model.from_config(cfg)
base = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
first = run_design(model, a, out, base=base, part=(0, 2))
second = run_design(model, a, out, base=base, part=(1, 2))
check("run_design: the two parts cover the points", sorted(first + second) == [0, 1, 2, 3])
check("run_design: a second call computes nothing", run_design(model, a, out, base=base) == [])
os.remove(os.path.join(out, "point_000002.npz"))
check("run_design: after a cut, only the missing point", run_design(model, a, out, base=base) == [2])
d = read_design(out)
ok = list(d["index"]) == [0, 1, 2, 3] and d["vectors"].shape == (4, model.layout.ndata)
for k in (0, 3):
    params = dict(base, **a[k])
    model.activate()
    model.update(params, likelihood_tables(params))
    ok &= np.array_equal(np.asarray(model.compute_data_vector(), dtype=float), d["vectors"][k])
check("read_design: the points' vectors, each as a direct computation gives it", ok)
print(f"sigma8 at the points: {np.round(d['sigma8'], 4).tolist()}", flush=True)

# 3.
try:
    run_design(model, a[:2], out, base=base)
    check("another design in the folder refused", False)
except ValueError:
    check("another design in the folder refused", True)
shutil.rmtree(out)
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
