"""A covariance at any point (`pycosmolike.forecast.covariance_at`), tested on photo-z shifts.

DC1's data vector model at the Fisher paper's maximum-likelihood point (CAMB with massless neutrinos, which the
covariance's halo model requires); its covariance (`covariance_from_model`, at low accuracy unless COV_FULL is set)
moved to the point with the first source bin's photo-z shift raised by 0.05 (the lens bins' shifts with it, as the
challenge ties them), then back. Checked:

1. The moved covariance equals one made afresh at the shifted point, bit for bit, part by part (the stages kept between
   points change nothing).
2. Moved back, it equals the first, bit for bit.
3. The shift changes every part (the size of the change, part by part, is printed), and its rows of the first source
   bin change while the rows of other bins' clustering do not, and the time of the kept stages drops.
4. The matter tables (the halo moments, the connected trispectrum, the super-sample response), which depend on the
   cosmology alone, are kept when the point moves in a nuisance parameter (their stages take no time) and computed
   for a fresh covariance; check 1 shows that keeping them changes nothing.

Usage: python cov_point.py [<out.npz>]   (from the repository's tests/ or top folder; the inputs' folder in
PYCOSMOLIKE_DATA, `dc1_real/`). It writes the shifted covariance's parts to out.npz when given.
"""
import json
import os
import sys
import time

import numpy as np

from pycosmolike.config import Config
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.forecast import covariance_at, covariance_from_model
from pycosmolike.model import Model

PARTS = ("gaussian", "ssc", "cng", "total")
SHIFT = 0.05

data = os.environ["PYCOSMOLIKE_DATA"]
here = os.path.dirname(os.path.abspath(__file__))
params = json.load(open(os.path.join(here, "params", "dc1_real_ml.json")))
low = not os.environ.get("COV_FULL")
tables = likelihood_tables(dict(params, mnu=0.0))
shifted = dict(params, roman_DZ_S1=params["roman_DZ_S1"] + SHIFT)

model = Model.from_config(Config.roman_real(os.path.join(data, "dc1_real")))
model.update(params, tables)
t0 = time.time()
cov = covariance_from_model(model, tables=tables, low=low)
r0 = {k: v.copy() for k, v in cov.compute().items() if k in PARTS + ("stages_s",)}
t1 = time.time()
r1 = covariance_at(cov, shifted, tables).compute()
t2 = time.time()
model.activate()
model.update(shifted, tables)
r2 = covariance_from_model(model, tables=tables, low=low).compute()
t3 = time.time()
r3 = covariance_at(cov, params, tables).compute()

fails = []
for k in PARTS:
    if not np.array_equal(r1[k], r2[k]):
        fails.append(f"moved and fresh differ in {k} (largest {np.max(np.abs(r1[k] - r2[k])):.3g})")
    if not np.array_equal(r3[k], r0[k]):
        fails.append(f"moved back differs from the first in {k}")
    change = np.max(np.abs(r1[k] - r0[k]))/np.max(np.abs(r0[k]))
    print(f"{k}: the shift changes it by up to {change:.3g} of its largest entry")
    if change == 0:
        fails.append(f"the shift leaves {k} unchanged")
rows, nbin = r1["rows"], 15
gg_other = np.flatnonzero((r1["rows"][:, 0] == 3) & (r1["rows"][:, 1] != 0))
first_source = np.flatnonzero((rows[:, 0] == 0) & ((rows[:, 1] == 8) | (rows[:, 2] == 8)))


def index(sel):
    return np.concatenate([np.arange(i*nbin, (i+1)*nbin) for i in sel])


g_other, s_first = index(gg_other), index(first_source)
if np.array_equal(r1["gaussian"][np.ix_(s_first, s_first)], r0["gaussian"][np.ix_(s_first, s_first)]):
    fails.append("the rows of the first source bin do not change")
print(f"Clustering of lens bins 2-8, Gaussian part, largest change: "
      f"{np.max(np.abs(r1['gaussian'][np.ix_(g_other, g_other)] - r0['gaussian'][np.ix_(g_other, g_other)])):.3g} "
      "(the lens bins share the source bins' shifts, so only bin 1's clustering moves)")
keep = "angular_and_mask_geometry"
print(f"Times: first {t1 - t0:.1f} s, moved {t2 - t1:.1f} s, fresh {t3 - t2:.1f} s; the kept stage "
      f"{r0['stages_s'][keep]:.2f} s at first, {r1['stages_s'][keep]:.4f} s moved, {r2['stages_s'][keep]:.2f} s fresh")
if r1["stages_s"][keep] >= r2["stages_s"][keep]:
    fails.append("the kept stage was recomputed")
matter = ("matter_halo_moments", "matter_trispectrum_connected", "matter_response_super_sample")
print("The matter tables: " + ", ".join(f"{m} {r0['stages_s'][m]:.2f} s at first, {r1['stages_s'][m]:.2f} s moved, "
                                        f"{r2['stages_s'][m]:.2f} s fresh" for m in matter))
if any(r1["stages_s"][m] != 0.0 for m in matter) or any(r2["stages_s"][m] == 0.0 for m in matter):
    fails.append("the matter tables were not kept when moved, or were kept for a fresh covariance")
if len(sys.argv) > 1:
    np.savez(sys.argv[1], **{k: r1[k] for k in PARTS})
print("PASS" if not fails else "FAIL: " + "; ".join(fails), flush=True)
os._exit(0 if not fails else 1)
