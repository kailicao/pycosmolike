"""Cache paths the step benchmark does not cover, legacy against the new classes, bit for bit, and the new classes'
sequence against a fresh Model at the last point (a stale cache would show there). From the review of Nov 20, 2026.

Sequence: ML tables + ML nuisance -> truth tables + ML nuisance (cosmology only, a chain's commonest step) -> truth
tables + lens bias moved (lenses only) -> truth tables with every table entry times (1 + 1e-15) (below CosmoLike's
change tolerance: the products must be kept) -> truth tables + source photo-z moved (sources only).

Usage, one process each, then the comparison:
    python oo_cache_paths.py <repo> legacy <folder>
    python oo_cache_paths.py <repo> model <folder>
    python oo_cache_paths.py <repo> fresh <folder>
    python oo_cache_paths.py <repo> compare <folder>   (prints PASS or the failures; exit status 1 on a failure)
The `legacy` mode needs the tree the branches `main` and `legacy` were split from; on `main` it stops.
"""
import json
import os
import sys

import numpy as np

repo, which, folder = sys.argv[1:4]
sys.path.insert(0, os.path.join(repo, "tests"))
sys.path.insert(0, repo)
import driver  # noqa: E402

if which == "compare":
    r = {w: np.load(os.path.join(folder, f"cache_paths_{w}.npz")) for w in ("legacy", "model", "fresh")}
    bad = [k for k in r["legacy"].files
           if not np.array_equal(r["legacy"][k].view(np.uint64), r["model"][k].view(np.uint64))]
    if not np.array_equal(r["model"]["src"].view(np.uint64), r["fresh"]["src"].view(np.uint64)):
        bad.append("src against a fresh Model")
    print("legacy against model:", r["legacy"].files, "; " + ("PASS" if not bad else f"FAILED: {bad}"), flush=True)
    sys.exit(1 if bad else 0)

B = os.environ["PYCOSMOLIKE_BUILD"]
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

if which == "legacy":
    ci = driver.load("py")
    driver.initialize(ci, driver.read_dataset(FOLDER, DATASET))

    def point(camb: str, p: dict) -> np.array:
        driver.set_params(ci, camb, p)
        return np.array(ci.compute_data_vector_masked())
else:
    from pycosmolike.config import Config
    from pycosmolike.likelihood import Likelihood
    from pycosmolike.model import Model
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
