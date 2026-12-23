"""The covariance's sums over multipoles on nodes (the setting `gaussian_nodes`, an option), on DC1's real-space
configuration at the maximum-likelihood point, the covariance of the data vector's model at low accuracy (about 3
minutes; the inputs' folder in PYCOSMOLIKE_DATA).

1. With every multipole a node (exact_lmax at the highest multipole), every part and the mean signal equal the exact
   sums' within 1e-12 of sqrt(C_ii C_jj), C the exact total (and of the largest signal): the weights' algebra adds
   nothing.
2. With the nodes {"exact_lmax": 300, "per_decade": 400}: every part within 1e-6 of sqrt(C_ii C_jj) of the exact
   sums', and the chi^2 of 1,000 draws from the exact covariance moves by less than 1e-4 (printed, with the stages'
   times).
3. The spectra are computed at the nodes only (`spectra_ell`), every multipole up to 300 among them; the mock
   generator takes the result, and refuses one whose nodes leave out multipoles below its split; the option is
   refused in Fourier space.

Usage: python cov_nodes.py
"""
import json
import os

import numpy as np

from pycosmolike.config import Config
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.forecast import covariance_from_model
from pycosmolike.mocks import MockGenerator
from pycosmolike.model import Model

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
PARTS = ("gaussian", "ssc", "cng", "total")
STAGES = ("all_pairs_gaussian_spectra", "gaussian_blocks", "observable_signal")
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


def worst(a, b):
    out = {}
    d = np.sqrt(np.diag(a["total"]))
    for part in PARTS:
        out[part] = float(np.max(np.abs(b[part] - a[part])/np.outer(d, d)))
    out["signal"] = float(np.max(np.abs(b["signal"] - a["signal"]))/np.max(np.abs(a["signal"])))
    return out


p = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
p["mnu"] = 0.0  # The covariance's matter tables require massless neutrinos.
tables = likelihood_tables(p)
model = Model.from_config(Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset"))
model.update(p, tables)
cov = covariance_from_model(model, p, tables, low=True)
exact = cov.compute()
ell_max = int(exact["ell"][-1])
print("exact: " + ", ".join(f"{k} {exact['stages_s'][k]:.2f} s" for k in STAGES), flush=True)

# 1.
cov.settings["gaussian_nodes"] = {"exact_lmax": ell_max, "per_decade": 400}
every = cov.compute()
w = worst(exact, every)
print("every multipole a node: " + ", ".join(f"{k} {v:.1e}" for k, v in w.items()), flush=True)
check("every multipole a node: the exact sums", max(w.values()) < 1e-12)

# 2.
cov.settings["gaussian_nodes"] = {"exact_lmax": 300, "per_decade": 400}
nodes = cov.compute()
w = worst(exact, nodes)
rng = np.random.default_rng(1)
draws = rng.multivariate_normal(np.zeros(len(exact["total"])), exact["total"], size=1000)
chi_exact = np.einsum("ij,jk,ik->i", draws, np.linalg.inv(exact["total"]), draws)
chi_nodes = np.einsum("ij,jk,ik->i", draws, np.linalg.inv(nodes["total"]), draws)
moved = float(np.max(np.abs(chi_nodes - chi_exact)))
print(f"nodes (300, 400), {len(nodes['spectra_ell'])} of {len(exact['ell'])} multipoles: "
      + ", ".join(f"{k} {nodes['stages_s'][k]:.2f} s" for k in STAGES), flush=True)
print("  against the exact sums: " + ", ".join(f"{k} {v:.1e}" for k, v in w.items())
      + f"; chi^2 (about {np.median(chi_exact):.0f}) moves by up to {moved:.1e}", flush=True)
check("nodes (300, 400): every part within 1e-6, chi^2 within 1e-4", max(w.values()) < 1e-6 and moved < 1e-4)

# 3.
low = nodes["spectra_ell"][nodes["spectra_ell"] <= 300]
check("the spectra at the nodes, every multipole up to 300 among them",
      len(nodes["spectra_ell"]) < len(nodes["ell"]) and np.array_equal(low, np.arange(2, 301)))
MockGenerator(nodes)
cov.settings["gaussian_nodes"] = {"exact_lmax": 100, "per_decade": 400}
coarse = cov.compute()
try:
    MockGenerator(coarse)
    check("the mocks refuse nodes that leave out multipoles below the split", False)
except ValueError as e:
    check("the mocks refuse nodes that leave out multipoles below the split", "l_split" in str(e))
try:
    cov.compute(space="fourier")
    check("refused in Fourier space", False)
except ValueError as e:
    print(f"  refused: {e}", flush=True)
    check("refused in Fourier space", "gaussian_nodes" in str(e))
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
