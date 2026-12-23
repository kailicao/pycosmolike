"""Massive neutrinos in the covariance of the data vector's model, the option `neutrinos: "cb"` (low accuracy, about
3 minutes; the inputs' folder in PYCOSMOLIKE_DATA, the borrowed code on Python's path as tests/README.md says).

1. With massless neutrinos, the option changes nothing: every part equal bit for bit to the default's.
2. With mnu = 0.06 eV, the default refuses (the C's halo model stops), and the option computes: every part finite,
   the total positive definite, and the global cosmology's linear power table restored after the computation.
3. The effect of mnu = 0.06 eV at the same Omega_m, part by part (the largest relative change of a diagonal entry),
   and on chi^2 (for residuals drawn from the massless covariance: the mean and spread of the change of chi^2), on
   the rows DC1's mask keeps; printed for the record, not checked.

Usage: python cov_neutrinos.py
"""
import json
import os

import numpy as np

from pycosmolike import Config, Likelihood, Model
from pycosmolike._translated.cosmolike import structs
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.forecast import covariance_from_model

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
PARTS = ("gaussian", "ssc", "cng", "total")
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


cfg = Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset")
model = Model.from_config(cfg)
keep = np.flatnonzero(Likelihood.from_config(cfg, model.layout).mask)
params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))


def covariance(mnu, neutrinos):
    p = dict(params, mnu=mnu)
    tables = likelihood_tables(p)
    model.activate()
    model.update(p, tables)
    cov = covariance_from_model(model, p, tables, choices={"neutrinos": neutrinos}, low=True)
    res = cov.compute()
    return {k: np.array(res[k]) for k in PARTS}


# 1.
plain = covariance(0.0, None)
cold = covariance(0.0, "cb")
check("massless: the option changes nothing, bit for bit", all(np.array_equal(plain[k], cold[k]) for k in PARTS))

# 2.
try:
    covariance(0.06, None)
    check("mnu = 0.06 refused by default", False)
except ValueError as e:
    check("mnu = 0.06 refused by default", "'neutrinos': 'cb'" in str(e))
massive = covariance(0.06, "cb")
check("mnu = 0.06 with the option: every part finite", all(np.all(np.isfinite(massive[k])) for k in PARTS))
eig = np.linalg.eigvalsh(massive["total"][np.ix_(keep, keep)])
check("mnu = 0.06 with the option: the total positive definite", eig[0] > 0)
c = structs.cosmology
check("the linear power table restored", c.lnPL.shape == (c.lnPL_nk + 1, c.lnPL_nz + 1)
      and not np.array_equal(c.lnPL[:c.lnPL_nk, :c.lnPL_nz], c.lnPL_cb[:c.lnPL_nk, :c.lnPL_nz]))

# 3.
for k in PARTS:
    d0 = np.diag(plain[k])[keep]
    d1 = np.diag(massive[k])[keep]
    nz = np.abs(d0) > 0
    print(f"mnu = 0.06 against 0, {k}: the largest diagonal change {np.max(np.abs(d1[nz]/d0[nz] - 1)):.4g}",
          flush=True)
A = plain["total"][np.ix_(keep, keep)]
B = massive["total"][np.ix_(keep, keep)]
M = np.linalg.solve(B, A)
n = len(keep)
print(f"mnu = 0.06 against 0, the total: mean delta chi^2 {np.trace(M) - n:.4g}, spread "
      f"{np.sqrt(2*np.trace((M - np.eye(n)) @ (M - np.eye(n)))):.4g}", flush=True)
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
