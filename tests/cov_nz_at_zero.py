"""The covariance where a photo-z shift moves a bin's galaxies to z = 0 (the choice `nz_at_zero` "keep"), at low
accuracy on DC1's real-space survey, massless neutrinos.

  1. Where the C's rule accepts the point (roman_DZ_S1 = -0.005): the same bits as with "refuse".
  2. Beyond it (-0.0055, which "refuse" refuses): every part finite, the total positive definite, and its change from
     the accepted point below 0.01 of sqrt(C_ii C_jj), as a move of 0.0005 makes on either side of the edge.
  3. At -0.009 (three of the challenge's prior widths): twice the efficiency's grid moves the total no more than it
     does at the accepted point, within 10%.
  4. The translation's rule is back in place after a covariance.

Usage: python cov_nz_at_zero.py   (the inputs' folder in PYCOSMOLIKE_DATA; about 4 minutes on 1 thread)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Model
from pycosmolike._translated.cosmolike.covariances import spectra_cov
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.forecast import SupportError, covariance_from_model

PARTS = ("gaussian", "ssc", "cng", "total")
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


with open(os.path.join(HERE, "params", "dc1_real_ml.json")) as file:
    point = dict(json.load(file), mnu=0.0)
tables = likelihood_tables(point)
model = Model.from_config(Config.from_dataset(os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real"), "dc1.dataset"))
model.update(point, tables)


def parts(shift, rule, **accuracy):
    cov = covariance_from_model(model, dict(point, roman_DZ_S1=shift), tables, low=True,
                                choices={"nz_at_zero": rule}, **accuracy)
    result = cov.compute()
    return {name: result[name].copy() for name in PARTS}


def largest_change(a, b):
    return float(np.max(np.abs(a["total"] - b["total"])/scale))


accepted = parts(-0.005, "refuse")
error_bars = np.sqrt(np.diag(accepted["total"]))
scale = np.outer(error_bars, error_bars)
kept = parts(-0.005, "keep")
check("an accepted point, the same bits", all(np.array_equal(accepted[name], kept[name]) for name in PARTS))

try:
    parts(-0.0055, "refuse")
    check("-0.0055 refused", False)
except SupportError as error:
    check("-0.0055 refused, the choice named", "nz_at_zero" in str(error))
beyond = parts(-0.0055, "keep")
change = largest_change(beyond, kept)
smallest = np.linalg.eigvalsh(beyond["total"]/scale)[0]
check(f"-0.0055 kept: change {change:.2g}, smallest eigenvalue {smallest:.2g}",
      all(np.all(np.isfinite(beyond[name])) for name in PARTS) and change < 0.01 and smallest > 0)

finer = [largest_change(parts(shift, "keep"), parts(shift, "keep", window_accuracyboost=2))
         for shift in (-0.005, -0.009)]
check(f"twice the grid: {finer[0]:.3g} at -0.005, {finer[1]:.3g} at -0.009", finer[1] <= 1.1*finer[0])
check("the C's rule back in place", spectra_cov.NZ_AT_ZERO == "refuse")

print("FAIL: " + str(fails) if fails else "PASS", flush=True)
sys.stdout.flush()
os._exit(1 if fails else 0)
