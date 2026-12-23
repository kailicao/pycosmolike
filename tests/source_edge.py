"""The option `accuracy.source_edge` (`pycosmolike.support.settings`): the far edge of the source integrals at the
table's top, the June 2025 code's, against the default edge moved by the largest positive photo-z shift.

Under "dc1", at the Fisher paper's MAP point (params/fisher_dc1_real.json), DC1's real-space data vector:

1. With every source shift negative, the two edges coincide: the vectors are equal, bit for bit.
2. The derivative in the largest shift, Delta z_2 (the five-point stencil at the challenge's ref.scale/2^14, as the
   paper's derivatives), against the June 2025 C build's, frozen in references/source_edge_c25.npz from the
   reproduction of the paper's derivatives of Nov 20, 2026 (CoCoA aa1530b2 with cocoa_roman_real 8a13be5 and CAMB
   1.5.9, the same point and step; the rows DC1's mask keeps): with the fixed edge, a relative norm of the difference
   under 1e-3 (the reproduction: 3.5e-4, as for the other seven shifts); with the shifted edge, at least five times
   larger (the reproduction: 2.9e-3, from the cosmic-shear pairs of bin 8). Both printed.

Usage: python source_edge.py   (needs CAMB 1.5.9, the "dc1" version's, on Python's path; about 3 minutes)
"""
import json
import os

import numpy as np

from pycosmolike.support import settings

settings.set_cosmolike_version("dc1")
from pycosmolike import Config, Model  # noqa: E402
from pycosmolike.cosmology.camb_run import likelihood_tables  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]  # the dataset folder dc1_real/
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


import camb  # noqa: E402
if camb.__version__ != "1.5.9":
    print(f"CAMB {camb.__version__}, not 1.5.9: the comparison with the 2025 C would not hold; FAIL", flush=True)
    os._exit(1)
inputs = json.load(open(os.path.join(HERE, "params", "fisher_dc1_real.json")))
point = inputs["point"]
tables = likelihood_tables(point, kmax=5.0)
models = {}
for edge in ("shifted", "fixed"):
    cfg = Config.roman_real(os.path.join(DATA, "dc1_real"))
    cfg.accuracy.source_edge = edge
    models[edge] = Model.from_config(cfg)


def vector(edge, p):
    m = models[edge]
    m.activate()
    m.update(p, tables)
    return np.array(m.compute_data_vector())


# 1.
negative = dict(point, **{f"roman_DZ_S{j+1}": -abs(point[f"roman_DZ_S{j+1}"]) - 1e-4 for j in range(8)})
same = np.array_equal(vector("shifted", negative), vector("fixed", negative))
check("every shift negative: the two edges give the same vector", same)

# 2.
record = np.load(os.path.join(HERE, "references", "source_edge_c25.npz"))
keep = record["keep"]
c25 = record["d_roman_DZ_S2"][keep]
h = inputs["ref_scale"]["roman_DZ_S2"]/2.0**int(inputs["steps"]["roman_DZ_S2"])
rel = {}
for edge in ("shifted", "fixed"):
    v = {k: vector(edge, dict(point, roman_DZ_S2=point["roman_DZ_S2"] + k*h)) for k in (-2, -1, 1, 2)}
    d = ((v[-2] - 8*v[-1] + 8*v[1] - v[2])/(12*h))[keep]
    rel[edge] = np.linalg.norm(d - c25)/np.linalg.norm(c25)
    print(f"{edge} edge: |d - d_2025| / |d_2025| = {rel[edge]:.3e}", flush=True)
check("the fixed edge's derivative within 1e-3 of the 2025 C's", rel["fixed"] < 1e-3)
check("the shifted edge's at least five times farther", rel["shifted"] > 5*rel["fixed"])
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
