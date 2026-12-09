"""The package's CAMB run for a forecast (`pycosmolike.cosmology.camb_run.camb_tables`) against the core's own
(`get_camb_cosmology` of cocoa-cosmolike-core, on Python's path): every table identical bit for bit, for the DC1
covariance's cosmology and for two others (massive neutrinos with w0 and wa; the accuracy boosted).

Usage: python camb_tables.py <repo>   (needs CAMB and the core's checkout on PYTHONPATH; prints PASS or the failures;
exit status 1 on a failure)
"""
import json
import os
import sys

import numpy as np

repo = sys.argv[1]
sys.path.insert(0, repo)
from pycosmolike.cosmology.camb_run import camb_tables  # noqa: E402
from pycosmolike.covariance.covariance import borrowed  # noqa: E402

get_camb_cosmology = borrowed("cosmolike_notebook_utils.camb_cosmology").get_camb_cosmology
P = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))
DC1 = dict(omegam=P["omegam"], omegab=P["omegab"], H0=P["H0"], ns=P["ns"], As_1e9=P["As_1e9"], w=-1.0, w0pwa=-1.0,
           mnu=0.0, AccuracyBoost=1.0, CLAccuracyBoost=1.0, CAMBAccuracyBoost=1.0, kmax=20.0, k_per_logint=20,
           non_linear_emul=2, lens_potential_accuracy=1.0, halofit_version="takahashi")  # the Roman adapter's settings
CASES = {"DC1's covariance": DC1,
         "massive neutrinos, w0 and wa": dict(DC1, mnu=0.06, w=-0.9, w0pwa=-1.2),
         "accuracy boosted": dict(DC1, AccuracyBoost=2.0)}
NAMES = ("log10k_2D", "z_2D", "lnP_linear", "lnP_nonlinear", "G", "z_G", "z_1D", "chi", "omegan2", "lnP_linear_cb")
failures = []
for case, cosmology in CASES.items():
    a, b = camb_tables(**cosmology), get_camb_cosmology(**cosmology)
    bad = [n for n, x, y in zip(NAMES, a, b)
           if np.shape(x) != np.shape(y) or np.asarray(x, float).tobytes() != np.asarray(y, float).tobytes()]
    print(f"{case}: {len(NAMES)} tables, " + ("identical" if not bad else f"DIFFERENT: {bad}"), flush=True)
    failures += [f"{case}: {n}" for n in bad]
print("PASS" if not failures else f"FAILED: {failures}", flush=True)
sys.exit(1 if failures else 0)
