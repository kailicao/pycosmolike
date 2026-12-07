"""The step benchmark: the DC1 real-space data vector at the ML point, from the legacy path or from the new classes,
with its times (one thread; setup, first vector, then ROUNDS vectors each recomputing every cosmology cache).

Usage: python oo_bench.py <repo> legacy|model <out.npy> [ref.npy] [rounds]
The `legacy` mode needs the tree the branches `main` and `legacy` were split from; on `main` it stops.
"""
import json
import os
import statistics
import sys
import time

import numpy as np

repo, which, out = sys.argv[1], sys.argv[2], sys.argv[3]
ref = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
rounds = int(sys.argv[5]) if len(sys.argv) > 5 else 5
sys.path.insert(0, os.path.join(repo, "tests"))
sys.path.insert(0, repo)
import driver  # noqa: E402

B = os.environ["PYCOSMOLIKE_BUILD"]
FOLDER, DATASET = os.path.join(B, "dc1_real"), "dc1.dataset"
CAMB = os.environ.get("BENCH_CAMB", os.path.join(B, "camb_dc1_real_ml.npz"))
PARAMS = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))
# A second point in the same process, nuisance parameters moved (the same CAMB tables): the update path.
PARAMS2 = {k: (v*1.02 if k.startswith(("roman_B1_", "roman_A1_"))
               else v + 1e-3 if k.startswith(("roman_M", "roman_DZ_S")) else v) for k, v in PARAMS.items()}
PARAMS2.update({f"roman_PM{i}": 0.1*i for i in range(1, 9)})

t0 = time.perf_counter()
if which == "legacy":
    from pycosmolike._cosmolike.cosmolike import generic_interface as gi
    ci = driver.load("py")
    driver.initialize(ci, driver.read_dataset(FOLDER, DATASET))

    def point(force, p=PARAMS):
        gi.force_cache_update_test = int(force)
        driver.set_params(ci, CAMB, p)
        gi.force_cache_update_test = 0
        return np.array(ci.compute_data_vector_masked())
else:
    from pycosmolike.config import Config
    from pycosmolike.model import Model
    cfg = Config.from_dataset(FOLDER, DATASET)
    model = Model.from_config(cfg)
    try:
        from pycosmolike.likelihood import Likelihood
        like = Likelihood.from_config(cfg, model.layout)
        like.apply()
        mask = like.mask
    except ImportError:  # Before the likelihood's family: the legacy IP's mask.
        from pycosmolike._cosmolike.cosmolike import generic_interface as gi
        mask = gi.IP.get_instance().get_mask_2()
    tables = dict(np.load(CAMB))

    def point(force, p=PARAMS):
        model.update(p, tables, force=force)
        return model.compute_data_vector(mask)
t1 = time.perf_counter()
dv = point(False)
t2 = time.perf_counter()
times = []
for _ in range(rounds):
    s = time.perf_counter()
    dv2 = point(True)
    times.append(time.perf_counter() - s)
    if not np.array_equal(dv2, dv):
        print("WARNING: a forced round differs from the first vector")
np.save(out, dv)
dv2 = point(False, PARAMS2)
np.save(out.replace(".npy", "_p2.npy"), dv2)
dv3 = point(False)
if not np.array_equal(dv3, dv):
    print("WARNING: back at the first point, the vector differs from the first")
line = (f"{which}: setup {t1-t0:.2f} s, first vector {t2-t1:.2f} s, steady {statistics.median(times):.3f} s "
        f"(median of {rounds}; min {min(times):.3f}), {dv.size} entries")
if ref:
    r = np.load(ref)
    same = r.shape == dv.shape and np.array_equal(r.view(np.uint64), dv.view(np.uint64))
    line += f"; bit for bit vs {os.path.basename(ref)}: {'IDENTICAL' if same else 'DIFFERENT'}"
    r2 = np.load(ref.replace(".npy", "_p2.npy"))
    line += f"; second point: {'IDENTICAL' if np.array_equal(r2.view(np.uint64), dv2.view(np.uint64)) else 'DIFFERENT'}"
    if not same and r.shape == dv.shape:
        d = np.abs(r - dv); k = int(np.argmax(d))
        line += f" (max |diff| {d[k]:.3e} at {k}, {int(np.sum(r != dv))} entries differ)"
if which == "model" and "like" in globals():
    line += f"; chi2 {float(like.chi2(dv))!r}"
elif which == "legacy":
    line += f"; chi2 {float(gi.IP.get_instance().get_chi2(dv))!r}"
print(line, flush=True)
