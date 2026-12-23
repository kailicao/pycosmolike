"""The option `accuracy.nonlimber_magnification`: the lenses' magnification in clustering's non-Limber sums, against the
Roman data challenge's magnified real-space vector (its alternate v11, made with the core's code of 2025).

  1. Without magnification, "nz_range" leaves the vector as it is but for the rounding of the range's edges.
  2. With it, only w moves.
  3. Against the challenge's v11, at the real-space challenge's assumed truth with the cosmology of the Fourier one
     (where v10 to v12 were made) and b_mag = 0.3 i in lens bin i: with the
     default, a Delta chi^2 of w near 100, under the challenge's covariance and mask; with "nz_range" and the version
     "dc1", under 2, nearly all of it from lens bin 7, whose sum stopped at a lower multipole in the file.

Usage: python nonlimber_magnification.py   (the inputs' folder in PYCOSMOLIKE_DATA, the challenge's repository in it;
about half a minute on one thread)
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.fisher import read_covariance

DATA = os.environ["PYCOSMOLIKE_DATA"]
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


with open(os.path.join(HERE, "params", "dc1_real_assumed_truth.json")) as file:
    point = json.load(file)
with open(os.path.join(HERE, "params", "dc1_fourier_assumed_truth.json")) as file:
    cosmology = json.load(file)
point.update({name: cosmology[name] for name in ("omegam", "omegab", "H0", "ns", "As_1e9")}, mnu=0.06)
magnified = dict(point, **{f"roman_BMAG_{i}": 0.3*i for i in range(1, 9)})
tables = likelihood_tables(point)


def vectors(**accuracy):
    """The data vector without and with magnification."""
    config = Config.roman_real(os.path.join(DATA, "dc1_real"))
    config.accuracy.update(accuracy)
    model = Model.from_config(config)
    out = []
    for p in (point, magnified):
        model.update(p, tables)
        out.append(np.array(model.compute_data_vector()))
    return out


w = np.arange(2115) >= 1995
default, own_range = vectors(), vectors(nonlimber_magnification="nz_range")
old = vectors(nonlimber_magnification="nz_range", cosmolike_version="dc1")
moved = np.max(np.abs(own_range[0] - default[0])[w]/np.max(np.abs(default[0][w])))
check(f"without magnification, w within {moved:.1e} of its largest value, the others bit for bit",
      moved < 1e-7 and np.array_equal(default[0][~w], own_range[0][~w]))
check("with it, the other probes bit for bit, and w moves", np.array_equal(default[1][~w], own_range[1][~w])
      and not np.allclose(default[1][w], own_range[1][w], rtol=1e-3))
keep = w & (np.loadtxt(os.path.join(DATA, "dc1_real", "dc1.mask"))[:, 1] > 0.5)
covariance = read_covariance(os.path.join(DATA, "dc1_real", "cov_dc1"), n=2115)["total"][np.ix_(keep, keep)]
file = np.loadtxt(os.path.join(DATA, "roman_cpip_data_challenge", "data_challenge1_real_medium", "alternates",
                               "dc1_v11.modelvector"))[:, 1]
chi2 = {}
for name, vector in (("default", default[1]), ("nz_range", own_range[1]), ("nz_range, dc1", old[1])):
    residual = (vector - file)[keep]
    chi2[name] = residual @ np.linalg.solve(covariance, residual)
print("w against the challenge's v11, Delta chi^2:", {name: round(float(v), 3) for name, v in chi2.items()})
check("the option reproduces the file", chi2["default"] > 50 and chi2["nz_range"] < 2 and chi2["nz_range, dc1"] < 2)
try:
    Config.from_dict({"accuracy": {"nonlimber_magnification": "bin"}}).ntable()
    check("an unknown value refused", False)
except Exception as error:
    check("an unknown value refused", "nonlimber_magnification" in str(error))
print("PASS" if not fails else f"FAIL: {fails}")
sys.stdout.flush()
os._exit(1 if fails else 0)
