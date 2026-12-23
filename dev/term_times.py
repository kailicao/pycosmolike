"""The time of each term of DC1's real-space vector, and of its covariance's stages, in the package: beside the C's
(docs/speed.md, term by term).

  vector      Vectors alternate between two points, so that every cosmology cache is recomputed; at each, the terms in
              an order that puts each table's time on the first method that needs it. The median of the rounds after
              the first two.
  covariance  The forecast's covariance (`covariance_from_forecast`, the C's own model), by `Covariance.compute`'s
              stages; "low" for the coarse accuracy.

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA:
    python dev/term_times.py vector [rounds=12]
    python dev/term_times.py covariance [low]
"""
import collections
import json
import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Likelihood, Model
from pycosmolike.forecast import covariance_from_forecast, roman_dc1_settings

DATA, PARAMS = os.environ["PYCOSMOLIKE_DATA"], os.path.join(HERE, "..", "tests", "params")


def point(name):
    with open(os.path.join(PARAMS, f"dc1_real_{name}.json")) as file:
        return json.load(file)


if sys.argv[1] == "vector":
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    config = Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset")
    model = Model.from_config(config)
    mask = Likelihood.from_config(config, model.layout).mask
    points = [(point(name), dict(np.load(os.path.join(DATA, f"camb_dc1_real_{file}.npz"))))
              for name, file in (("ml", "ml"), ("assumed_truth", "truth"))]
    times = collections.defaultdict(list)
    for i in range(rounds + 2):
        for name, call in (("update", lambda: model.update(*points[i % 2])), ("xi_pm", model.two_point.xi_pm),
                           ("gamma_t", model.two_point.gamma_t), ("w", model.two_point.w),
                           ("compute_data_vector", lambda: model.compute_data_vector(mask))):
            start = time.perf_counter()
            call()
            times[name].append(time.perf_counter() - start)
    for name, values in times.items():
        print(f"{name}: {1e3*statistics.median(values[2:]):.1f} ms (least {1e3*min(values[2:]):.1f})")
    whole = [sum(v[i] for v in times.values()) for i in range(2, rounds + 2)]
    print(f"in all: {1e3*statistics.median(whole):.1f} ms (least {1e3*min(whole):.1f})", flush=True)
else:
    cov = covariance_from_forecast(roman_dc1_settings(point("ml"), low="low" in sys.argv), DATA)
    start = time.perf_counter()
    result = cov.compute()
    for name, seconds in result["stages_s"].items():
        print(f"{name}: {seconds:.2f} s")
    print(f"in all: {time.perf_counter() - start:.1f} s", flush=True)
os._exit(0)
