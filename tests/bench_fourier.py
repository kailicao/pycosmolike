"""The Fourier-space benchmark: the DC1 Fourier vector at the ML point (the Roman Fourier project's dataset, with its
likelihood's excluded GGL pairs), from the classes, with times and chi2.

Usage: python bench_fourier.py <repo> <camb.npz> <limber_gs> <limber_gg> <out.npy> [ref.npy] [rounds]
(the inputs' folder in PYCOSMOLIKE_DATA)
"""
import json
import os
import statistics
import sys
import time

import numpy as np

repo, camb, lgs, lgg, out = sys.argv[1:6]
ref = sys.argv[6] if len(sys.argv) > 6 and sys.argv[6] != "-" else None
rounds = int(sys.argv[7]) if len(sys.argv) > 7 else 5
lgs, lgg = int(lgs), int(lgg)
sys.path.insert(0, repo)

FOLDER = os.path.join(os.environ["PYCOSMOLIKE_DATA"], "fourier", "dc1_fourier")  # the Fourier project's dataset
PARAMS = json.load(open(os.path.join(repo, "tests/params/dc1_fourier_ml.json")))
t0 = time.perf_counter()  # the setup's time includes the package's import
from pycosmolike.config import Config  # noqa: E402
from pycosmolike.likelihood import Likelihood  # noqa: E402
from pycosmolike.model import Model  # noqa: E402
cfg = Config.from_dataset(FOLDER, "dc1.dataset", layout={"ggl_exclude": [[7, 0], [7, 1]], "fourier_bands": "centers"},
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
line = (f"model fourier {lgs}/{lgg}: setup {t1-t0:.2f} s, first {t2-t1:.2f} s, "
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
