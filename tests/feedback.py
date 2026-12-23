"""Baryonic feedback as a provider (`pycosmolike/cosmology/feedback.py`), on DC1's real-space model (about a minute;
the inputs' folder in PYCOSMOLIKE_DATA; a checkout of cocoa-cosmolike-core on Python's path, as for the covariance's
tests).

1. A ratio of 1 leaves the tables and the data vector unchanged, bit for bit.
2. CosmoLike's scenarios read from the core (`core_scenario`): every label of `init_baryons` parses into its table's
   shape; the interpolation returns the table at its nodes; with BAHAMAS-1 (T_AGN = 10^7.8 K), xi+ falls at the
   smallest angles and the data vector moves by a Delta chi^2 under DC1's covariance (printed).
3. CAMB's HMcode-2020 feedback (`hmcode_feedback`, log10 T_AGN = 7.8): no change on large scales (|S - 1| < 1e-3 at
   k = 0.01 h/Mpc), a suppression at k = 5 h/Mpc; its Delta chi^2 printed beside BAHAMAS-1's.
4. The principal components of the core's 11 scenarios (`principal_components`, in DC1's covariance's metric): with
   all 11, every scenario's change captured to 1e-10; with 4, the fraction each keeps printed, rising with the
   number kept.

Usage: python feedback.py
"""
import json
import os
import sys

import numpy as np

from pycosmolike import Config, Likelihood, Model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.cosmology.feedback import (FeedbackProvider, core_scenario, core_scenarios, hmcode_feedback,
                                            principal_components)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
CORE = next(d for d in sys.path if os.path.isfile(os.path.join(d, "cosmolike", "baryons.c")))  # the core's checkout
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


cfg = Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset")
model = Model.from_config(cfg)
like = Likelihood.from_config(cfg, model.layout)
params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
tables = likelihood_tables(params)


def vector(t):
    model.update(params, t)
    return np.asarray(model.compute_data_vector(), dtype=float)


base = vector(tables)
like_base = Likelihood(base, like.cov, model.layout, like.mask)

# 1.
same = FeedbackProvider(tables, lambda lk, z: np.ones((len(lk), len(z)))).tables()
unchanged = all(np.array_equal(np.asarray(same[k]), np.asarray(tables[k])) for k in tables)
check("a ratio of 1: the tables unchanged", unchanged)
check("a ratio of 1: the data vector unchanged", np.array_equal(vector(same), base))

# 2.
labels = core_scenarios(CORE)
ok = len(labels) > 0
for label in labels:
    r = core_scenario(label, CORE)
    ok &= r.table.shape == (r.log10k.size, r.a.size)
check(f"the core's {len(labels)} scenarios parse", ok)
bahamas = core_scenario("BAHAMAS-1", CORE)
check("the interpolation at the nodes", np.abs(bahamas(bahamas.log10k, 1/bahamas.a - 1)/10**bahamas.table - 1).max()
      < 1e-14)
fb = vector(FeedbackProvider(tables, bahamas))
nth = int(cfg.layout.n_theta)
npair = int(cfg.survey.source_ntomo)*(int(cfg.survey.source_ntomo) + 1)//2  # xi+ first, nth angles per pair
first = np.arange(npair)*nth
check("BAHAMAS-1: xi+ falls at the smallest angle of every pair", np.all(fb[first] < base[first]))
print(f"BAHAMAS-1: Delta chi^2 under DC1's covariance {like_base.chi2(fb):.2f}", flush=True)

# 3.
hm = hmcode_feedback(params, 7.8)
s = hm(np.array([-2.0, np.log10(5.0)]), np.array([0.0]))
print(f"HMcode-2020, log10 T_AGN = 7.8: S at k = 0.01 and 5 h/Mpc, z = 0: {s[0, 0]:.5f}, {s[1, 0]:.4f}", flush=True)
check("HMcode feedback: none on large scales, a suppression at k = 5 h/Mpc", abs(s[0, 0] - 1) < 1e-3 and s[1, 0] < 1)
hv = vector(FeedbackProvider(tables, hm))
print(f"HMcode-2020 feedback: Delta chi^2 under DC1's covariance {like_base.chi2(hv):.2f}", flush=True)

# 4.
suite = {label: core_scenario(label, CORE) for label in labels}
full, info = principal_components(model, params, tables, suite, like.cov, like.mask, n=len(labels))
check("all components: every scenario captured", min(info["captured"].values()) > 1 - 1e-10)
fractions = []
for n in (1, 2, 4):
    unused, info_n = principal_components(model, params, tables, suite, like.cov, like.mask, n=n)
    fractions.append(min(info_n["captured"].values()))
    print(f"{n} components: the least captured scenario keeps {fractions[-1]:.4f} of its change", flush=True)
print("Delta chi^2 of each scenario: " + ", ".join(f"{k} {v:.0f}" for k, v in info["chi2"].items()), flush=True)
check("the captured fraction rising with the number kept", np.all(np.diff(fractions) >= 0))
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
