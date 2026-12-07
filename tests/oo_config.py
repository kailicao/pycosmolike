"""The package's YAML configuration against today's dataset file on DC1: `Config.roman_real(folder)` and
`Config.from_dataset(folder, "dc1.dataset")` must give the same settings (`to_dict()`) and the same data vector, bit
for bit. Skipped (exit status 0, "SKIPPED") when PyYAML is missing, since it is an optional dependency.

Usage: python oo_config.py <repo>   (prints PASS or the failures; exit status 1 on a failure)
"""
import json
import os
import sys

import numpy as np

repo = sys.argv[1]
sys.path.insert(0, repo)
try:
    import yaml  # noqa: F401
except ImportError:
    print("SKIPPED: PyYAML is not installed", flush=True)
    sys.exit(0)
from pycosmolike.config import Config  # noqa: E402
from pycosmolike.likelihood import Likelihood  # noqa: E402
from pycosmolike.model import Model  # noqa: E402

B = os.environ["PYCOSMOLIKE_BUILD"]
FOLDER = os.path.join(B, "dc1_real")
P = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))
ML = dict(np.load(os.path.join(B, "camb_dc1_real_ml.npz")))
cy, cd = Config.roman_real(FOLDER), Config.from_dataset(FOLDER, "dc1.dataset")
dy, dd = cy.to_dict(), cd.to_dict()
diff = [f"{s}.{k}" for s in dd for k in dd[s] if dy[s][k] != dd[s][k]]
print("settings that differ:", diff or "none", flush=True)
vectors = []
for cfg in (cy, cd):
    m = Model.from_config(cfg)
    m.update(P, ML)
    vectors.append(m.compute_data_vector(Likelihood.from_config(cfg, m.layout).mask))
same = np.array_equal(vectors[0].view(np.uint64), vectors[1].view(np.uint64))
print("data vectors bit for bit:", same, flush=True)
print("PASS" if not diff and same else "FAILED", flush=True)
sys.exit(0 if not diff and same else 1)
