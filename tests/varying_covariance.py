"""A likelihood whose covariance follows the point (`VaryingCovarianceLikelihood`), and the Cobaya adapter's
`covariance: model` with a stand-in for Cobaya (about 2 minutes; the inputs' folder in PYCOSMOLIKE_DATA).

1. With DC1's covariance file as a constant: chi^2 equal to `Likelihood.chi2`'s, and ln det C to NumPy's `slogdet`
   of the kept rows, within 1e-10 relative; the same with the precision matrix (`precision=True`).
2. A matrix that is not positive definite raises `ValueError` naming the smallest eigenvalue.
3. The covariance of the data vector's model at two points (low accuracy, `covariance_from_model` then
   `covariance_at`): ln det C and the log-likelihood change between them, each point's smallest eigenvalue is
   recorded and positive.
4. The Cobaya adapter (`pycosmolike/cobaya.py`) with a stand-in for Cobaya's `Likelihood` base class and provider:
   with `covariance: fixed`, -chi^2/2 of the classes; with `covariance: model` (low accuracy), the log-likelihood of
   item 3's first point, bit for bit.
5. `VaryingCovarianceLikelihood.from_model`: item 3's two log-likelihoods bit for bit; with the option
   `gaussian_nodes` (its default nodes), within 1e-4 of them, and through the adapter's `covariance_nodes`, the first
   point's of `from_model` with the nodes, bit for bit; `covariance_nodes` with `covariance: fixed` refused.

Usage: python varying_covariance.py
"""
import json
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]

# The stand-in for Cobaya: the base class the adapter derives from, before the adapter is imported.
cobaya = types.ModuleType("cobaya")
cobaya_likelihood = types.ModuleType("cobaya.likelihood")


class _StandIn:
    def __init__(self, **options):
        for k, v in options.items():
            setattr(self, k, v)
        self.log = None
        self.initialize()


cobaya_likelihood.Likelihood = _StandIn
cobaya.likelihood = cobaya_likelihood
sys.modules["cobaya"], sys.modules["cobaya.likelihood"] = cobaya, cobaya_likelihood

from pycosmolike import Config, Likelihood, Model  # noqa: E402
from pycosmolike.cobaya import CosmolikeLikelihood  # noqa: E402
from pycosmolike.cosmology.camb_run import likelihood_tables  # noqa: E402
from pycosmolike.forecast import covariance_at, covariance_from_model  # noqa: E402
from pycosmolike.likelihood import VaryingCovarianceLikelihood  # noqa: E402

fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


cfg = Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset")
model = Model.from_config(cfg)
like = Likelihood.from_config(cfg, model.layout)
params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
tables = likelihood_tables(dict(params, mnu=0.0))
model.update(params, tables)
theory = np.array(model.compute_data_vector())

# 1. A constant covariance.
keep = np.flatnonzero(like.mask)
fixed = VaryingCovarianceLikelihood(like.data, lambda p: like.cov, model.layout, like.mask)
fixed.update(params)
sign, logdet = np.linalg.slogdet(like.cov[np.ix_(keep, keep)])
check("chi^2 with a constant covariance equals Likelihood's",
      abs(fixed.chi2(theory)/like.chi2(theory) - 1) < 1e-10)
check("ln det C equals slogdet's", sign > 0 and abs(fixed.logdet/logdet - 1) < 1e-10)
prec = VaryingCovarianceLikelihood(like.data, lambda p: like.inv_cov, model.layout, like.mask, precision=True)
prec.update(params)
check("the same with the precision matrix",
      abs(prec.chi2(theory)/like.chi2(theory) - 1) < 1e-10 and abs(prec.logdet/logdet - 1) < 1e-10)
print(f"chi^2 {fixed.chi2(theory):.6f}, ln det C {fixed.logdet:.6f}, smallest eigenvalue "
      f"{fixed.smallest_eigenvalue:.4g}", flush=True)

# 2. Not positive definite.
bad = np.array(like.cov)
bad[keep[0], keep[1]] = bad[keep[1], keep[0]] = 2*np.sqrt(bad[keep[0], keep[0]]*bad[keep[1], keep[1]])
try:
    VaryingCovarianceLikelihood(like.data, lambda p: bad, model.layout, like.mask).update(params)
    check("a matrix not positive definite raises", False)
except ValueError as e:
    check("a matrix not positive definite raises, naming the smallest eigenvalue", "smallest eigenvalue" in str(e))

# 3. The model's covariance at two points.
state = {}


def model_covariance(point):
    p, t = point
    if "cov" not in state:
        state["cov"] = covariance_from_model(model, p, t, low=True)
    else:
        covariance_at(state["cov"], p, t)
    return state["cov"].compute()


varying = VaryingCovarianceLikelihood(like.data, model_covariance, model.layout, like.mask)
varying.update((params, tables))
first = varying.loglike(theory)
moved = dict(params, omegam=params["omegam"] + 0.01)
tables2 = likelihood_tables(dict(moved, mnu=0.0))
model.activate()
model.update(moved, tables2)
theory2 = np.array(model.compute_data_vector())
varying.update((moved, tables2))
second = varying.loglike(theory2)
r = varying.records
print(f"the model's covariance: ln det C {r[0]['logdet']:.4f} then {r[1]['logdet']:.4f}; log-likelihood {first:.4f} "
      f"then {second:.4f}; smallest eigenvalues {r[0]['smallest_eigenvalue']:.3g}, {r[1]['smallest_eigenvalue']:.3g}",
      flush=True)
check("ln det C and the log-likelihood change between the points", r[0]["logdet"] != r[1]["logdet"] and first != second)
check("each point's smallest eigenvalue recorded and positive", all(x["smallest_eigenvalue"] > 0 for x in r))

# 4. The Cobaya adapter with the stand-in, tables given as a theory component's.
provider = types.SimpleNamespace(get_result=lambda name: tables)
dataset = os.path.join(DATA, "dc1_real", "dc1.dataset")
values = dict(params)
fixed_cobaya = CosmolikeLikelihood(config=dataset, cosmology_tables="tables")
fixed_cobaya.provider = provider
check("covariance: fixed gives -chi^2/2 of the classes",
      fixed_cobaya.logp(**values) == -0.5*like.chi2(theory))
model_cobaya = CosmolikeLikelihood(config=dataset, cosmology_tables="tables", covariance="model", covariance_low=True)
model_cobaya.provider = provider
got = model_cobaya.logp(**values)
check("covariance: model gives item 3's first point's log-likelihood, bit for bit", got == first)
print(f"Cobaya stand-in, covariance: model: {got:.6f} (item 3: {first:.6f})", flush=True)

# 5. from_model, with and without the nodes.
values_at = []
for nodes in (None, True):
    model.activate()
    model.update(params, tables)
    made = VaryingCovarianceLikelihood.from_model(like.data, model, like.mask, low=True, gaussian_nodes=nodes)
    made.update((params, tables))
    a = made.loglike(theory)
    model.activate()
    model.update(moved, tables2)
    made.update((moved, tables2))
    values_at.append((a, made.loglike(theory2)))
(exact1, exact2), (nodes1, nodes2) = values_at
print(f"from_model: {exact1:.6f}, {exact2:.6f}; with the nodes {nodes1:.6f}, {nodes2:.6f}", flush=True)
check("from_model gives item 3's log-likelihoods, bit for bit", (exact1, exact2) == (first, second))
check("with the nodes, within 1e-4 of the exact sums", max(abs(nodes1 - exact1), abs(nodes2 - exact2)) < 1e-4)
nodes_cobaya = CosmolikeLikelihood(config=dataset, cosmology_tables="tables", covariance="model", covariance_low=True,
                                   covariance_nodes=True)
nodes_cobaya.provider = provider
check("covariance_nodes gives from_model's first point with the nodes, bit for bit",
      nodes_cobaya.logp(**values) == nodes1)
try:
    CosmolikeLikelihood(config=dataset, cosmology_tables="tables", covariance="fixed", covariance_nodes=True)
    check("covariance_nodes with covariance: fixed refused", False)
except ValueError:
    check("covariance_nodes with covariance: fixed refused", True)
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
