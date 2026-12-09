"""Cache paths the step benchmark does not cover: the classes' sequence of points, its last against a fresh Model, bit
for bit (a stale cache would show there).

Sequence: ML tables + ML nuisance -> truth tables + ML nuisance (cosmology only, a chain's commonest step) -> truth
tables + lens bias moved (lenses only) -> truth tables with every table entry times (1 + 1e-15) (below CosmoLike's
change tolerance: the products must be kept) -> truth tables + source photo-z moved (sources only).

Usage, one process each, then the comparison (the inputs' folder in PYCOSMOLIKE_DATA):
    python cache_paths.py <repo> model <folder>
    python cache_paths.py <repo> fresh <folder>
    python cache_paths.py <repo> compare <folder>   (prints PASS or the failures; exit status 1 on a failure)
"""
import json
import os
import sys

import numpy as np

repo, which, folder = sys.argv[1:4]
sys.path.insert(0, repo)

if which == "compare":
    r = {w: np.load(os.path.join(folder, f"cache_paths_{w}.npz")) for w in ("model", "fresh")}
    bad = []
    if not np.array_equal(r["model"]["src"].view(np.uint64), r["fresh"]["src"].view(np.uint64)):
        bad.append("src against a fresh Model")
    print("model's last point against a fresh Model:", "FAILED" if bad else "identical", flush=True)
    print("PASS" if not bad else f"FAILED: {bad}", flush=True)
    sys.exit(1 if bad else 0)

B = os.environ["PYCOSMOLIKE_DATA"]
FOLDER, DATASET = os.path.join(B, "dc1_real"), "dc1.dataset"
P = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))
ML, TR = os.path.join(B, "camb_dc1_real_ml.npz"), os.path.join(B, "camb_dc1_real_truth.npz")
tiny = os.path.join(folder, "camb_truth_tiny.npz")
if not os.path.exists(tiny):
    d = dict(np.load(TR))
    for k in ("lnP_linear", "lnP_nonlinear", "lnP_linear_cb", "G", "chi"):
        if k in d and np.size(d[k]):
            d[k] = d[k]*(1 + 1e-15)
    np.savez(tiny, **d)
P_lens = {k: (v*1.03 if k.startswith("roman_B1_") else v) for k, v in P.items()}
P_src = {k: (v + 2e-3 if k.startswith("roman_DZ_S") else v) for k, v in P_lens.items()}
steps = [("ml", ML, P), ("truth", TR, P), ("lens", TR, P_lens), ("tiny", tiny, P_lens), ("src", TR, P_src)]
if which == "fresh":
    steps = steps[-1:]

from pycosmolike.config import Config  # noqa: E402
from pycosmolike.likelihood import Likelihood  # noqa: E402
from pycosmolike.model import Model  # noqa: E402
cfg = Config.from_dataset(FOLDER, DATASET)
model = Model.from_config(cfg)
like = Likelihood.from_config(cfg, model.layout)
like.apply()


def point(camb: str, p: dict) -> np.array:
    model.update(p, dict(np.load(camb)))
    return model.compute_data_vector(like.mask)


res = {name: point(camb, p) for name, camb, p in steps}
np.savez(os.path.join(folder, f"cache_paths_{which}.npz"), **res)
print(which, "done:", list(res), flush=True)
