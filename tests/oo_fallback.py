"""Count the legacy engines TwoPoint falls back to during one forced real-space vector (should be none on DC1), and
the fallbacks `TwoPoint` logged in the whole run (`twopoint._FALLBACKS_LOGGED`, also none on DC1).

Usage: python oo_fallback.py <repo>   (exit status 1 if a legacy engine ran)
"""
import collections
import json
import os
import sys

import numpy as np

repo = sys.argv[1]
sys.path.insert(0, repo)
from pycosmolike.config import Config  # noqa: E402
from pycosmolike.model import Model  # noqa: E402
from pycosmolike.legacy.cosmolike import cosmo2D  # noqa: E402

B = os.environ["PYCOSMOLIKE_BUILD"]
m = Model.from_config(Config.from_dataset(os.path.join(B, "dc1_real"), "dc1.dataset"))
params = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))
tables = dict(np.load(os.path.join(B, "camb_dc1_real_ml.npz")))
m.update(params, tables)
m.compute_data_vector()
calls = collections.Counter()
for name in ("C_ss_tomo_limber_work", "C_gs_tomo_limber_work", "C_gg_tomo_limber_work", "C_ss_tomo_limber",
             "C_gs_tomo_limber", "C_gg_tomo_limber", "xi_pm_tomo", "w_gammat_tomo", "w_gg_tomo", "C_gs_tomo",
             "C_cl_tomo", "C_gs_tomo_core", "C_cl_tomo_core", "cfftlog_ells_p2", "limber_p_nodes_numba",
             "limber_source_args"):
    f = getattr(cosmo2D, name)

    def wrap(*a, _f=f, _n=name, **k):
        calls[_n] += 1
        return _f(*a, **k)
    setattr(cosmo2D, name, wrap)
m.update(params, tables, force=True)
m.compute_data_vector()
from pycosmolike import twopoint  # noqa: E402
print("legacy calls in a forced vector:", dict(calls), "; fallbacks logged:", sorted(twopoint._FALLBACKS_LOGGED))
sys.exit(1 if calls or twopoint._FALLBACKS_LOGGED else 0)
