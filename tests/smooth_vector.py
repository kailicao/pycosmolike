"""The data vector as a smooth function of the parameters: `accuracy.nonlimber_tolerance` 0 and `accuracy.source_edge`
3.99, a little below the n(z) table's top of 4, against the defaults, whose switches from one grid point to another
make it jump.

  1. A tolerance of 0.01 for gamma_t and 0.002 for w is the default's: with 0.01 set, gamma_t is the default's, bit for
     bit; a negative tolerance and an unknown edge are refused.
  2. Along lines in the photo-z shifts (all together; source bins 2, 5, and 8 alone), with both settings, the vector
     departs from a polynomial by less than 0.002 in the root of the chi^2; with the defaults, by over 0.01 on the
     lines of one bin.
  3. The two settings move the vector by less than 0.3 in chi^2.

Usage: python smooth_vector.py   (the inputs' folder in PYCOSMOLIKE_DATA; about two minutes on one thread)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Likelihood, Model
from pycosmolike.cosmology.camb_run import likelihood_tables

FOLDER = os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real")
SMOOTH = {"nonlimber_tolerance": 0, "source_edge": 3.99}
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


with open(os.path.join(HERE, "params", "dc1_real_assumed_truth.json")) as file:
    point = json.load(file)
tables = likelihood_tables(point)
line = np.linspace(-1, 1, 25)
shifts = [name for name in point if "_DZ_" in name]
powers = np.polynomial.chebyshev.chebvander(line, 7)
vectors, rough = {}, {}
for label, accuracy in (("default", {}), ("smooth", SMOOTH), ("tolerance 0.01", {"nonlimber_tolerance": 0.01})):
    config = Config.from_dataset(FOLDER, "dc1.dataset", accuracy=accuracy)
    model = Model.from_config(config)
    like = Likelihood.from_config(config, model.layout)
    model.update(point, tables)
    vectors[label] = np.array(model.compute_data_vector())
    if label.startswith("tolerance"):
        continue
    for which, moved in (("all", shifts), ("2", shifts[1:2]), ("5", shifts[4:5]), ("8", shifts[7:8])):
        path = []
        for t in line:
            model.update(dict(point, **{name: point[name] + 6e-4*t for name in moved}), tables)
            path.append(np.array(model.compute_data_vector()))
        left = np.array(path) - powers @ np.linalg.lstsq(powers, np.array(path), rcond=None)[0]
        rough[label, which] = max(np.sqrt(like.chi2((row + like.data)*like.mask)) for row in left)
last = model.layout.sizes[:2].sum()  # The end of gamma_t.
check("a tolerance of 0.01: gamma_t is the default's, bit for bit",
      np.array_equal(vectors["tolerance 0.01"][:last], vectors["default"][:last]))
for which in ("all", "2", "5", "8"):
    default, smooth = rough["default", which], rough["smooth", which]
    check(f"shifts of source bin(s) {which}: off a smooth curve by {default:.4f} by default, {smooth:.4f} with both "
          "settings", smooth < 2e-3 and (which == "all" or default > 0.01))
moved = like.chi2((vectors["smooth"] - vectors["default"] + like.data)*like.mask)
check(f"the settings move the vector by {moved:.3f} in chi^2", 0 < moved < 0.3)
try:
    Model.from_config(Config.from_dataset(FOLDER, "dc1.dataset", accuracy={"nonlimber_tolerance": -1}))
except ValueError as error:
    check(f"a negative tolerance refused ({error})", "nonlimber_tolerance" in str(error))
else:
    check("a negative tolerance refused", False)
try:
    Model.from_config(Config.from_dataset(FOLDER, "dc1.dataset", accuracy={"source_edge": "moved"}))
except ValueError as error:
    check(f"an unknown edge refused ({error})", "source_edge" in str(error))
else:
    check("an unknown edge refused", False)
print("PASS" if not fails else f"FAIL ({len(fails)}: {fails})", flush=True)
sys.stdout.flush()
os._exit(bool(fails))
