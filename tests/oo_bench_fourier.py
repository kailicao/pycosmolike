"""The Fourier-space benchmark: the DC1 Fourier vector at the ML point (the Roman Fourier project's assembly,
tests/fourier_project.py), from the legacy path or the new classes, with times and chi2.

Usage: python oo_bench_fourier.py <repo> legacy|model <camb.npz> <limber_gs> <limber_gg> <out.npy> [ref.npy] [rounds]
The `legacy` mode needs the tree the branches `main` and `legacy` were split from; on `main` it stops.
"""
import json
import os
import statistics
import sys
import time

import numpy as np

repo, which, camb, lgs, lgg, out = sys.argv[1:7]
ref = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] != "-" else None
rounds = int(sys.argv[8]) if len(sys.argv) > 8 else 5
lgs, lgg = int(lgs), int(lgg)
sys.path.insert(0, os.path.join(repo, "tests"))
sys.path.insert(0, repo)
import driver  # noqa: E402
import fourier_project as fp  # noqa: E402

PARAMS = json.load(open(os.path.join(repo, "tests/params/dc1_fourier_ml.json")))
t0 = time.perf_counter()
from pycosmolike._cosmolike.cosmolike import generic_interface as gi  # noqa: E402
if which == "legacy":
    ci = fp.load("py")
    fp.initialize(ci, driver.read_dataset(fp.FOLDER, fp.DATASET), lgs, lgg)

    def point(force):
        gi.force_cache_update_test = int(force)
        driver.set_params(ci, camb, PARAMS)
        gi.force_cache_update_test = 0
        return np.array(ci.compute_data_vector_masked())

    def chi2(dv):
        return float(ci.compute_chi2(dv))
else:
    from pycosmolike.config import Config
    from pycosmolike.likelihood import Likelihood
    from pycosmolike.model import Model
    cfg = Config.from_dataset(fp.FOLDER, fp.DATASET, layout={"ggl_exclude": [[7, 0], [7, 1]]},
                              twopoint={"adopt_limber_gs": lgs, "adopt_limber_gg": lgg})
    model = Model.from_config(cfg)
    like = Likelihood.from_config(cfg, model.layout)
    like.apply()
    tables = dict(np.load(camb))

    def point(force):
        model.update(PARAMS, tables, force=force)
        return model.compute_data_vector(like.mask)

    def chi2(dv):
        return float(like.chi2(dv))
t1 = time.perf_counter()
dv = point(False)
t2 = time.perf_counter()
times = []
for _ in range(rounds):
    s = time.perf_counter()
    if not np.array_equal(point(True), dv):
        print("WARNING: a forced round differs from the first vector")
    times.append(time.perf_counter() - s)
np.save(out, dv)
line = (f"{which} fourier {lgs}/{lgg}: setup {t1-t0:.2f} s, first {t2-t1:.2f} s, "
        f"steady {statistics.median(times):.3f} s"
        f" (median of {rounds}), {dv.size} entries; chi2 {chi2(dv)!r}")
if ref:
    r = np.load(ref)
    same = r.shape == dv.shape and np.array_equal(r.view(np.uint64), dv.view(np.uint64))
    line += f"; bit for bit vs {os.path.basename(ref)}: {'IDENTICAL' if same else 'DIFFERENT'}"
    if not same and r.shape == dv.shape:
        d = np.abs(r - dv); k = int(np.argmax(d))
        line += f" (max |diff| {d[k]:.3e} at {k}, {int(np.sum(r != dv))} differ)"
print(line, flush=True)
os._exit(0)
