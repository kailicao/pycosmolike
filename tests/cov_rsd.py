"""RSD in the covariance's Gaussian part, against the data vector's RSD (low accuracy unless COV_FULL is set).

The covariance of DC1's model at the maximum-likelihood point (`covariance_from_model`, massless neutrinos) is built
with the data vector's RSD (the default: in clustering alone, the nonlinear Limber RSD window at every multipole, and
below the non-Limber cutoff the exact Kaiser term less the linear Limber one, the data vector's hybrid) and without it
(`choices={"rsd": False}`). The covariance's `signal`, its Gaussian spectra projected on the angular bins, is the model
the covariance assumes; it is compared with the data vector (with RSD, and with `tracers.include_RSD_GG` 0 without it),
block by block, in units of the error bars of DC1's covariance:

1. RSD changes only the Gaussian part (the super-sample and connected parts bit for bit), not cosmic shear's block,
   and of the covariance's signal only w (as the data vector's switch, `tests/rsd_switch.py`).
2. The covariance's signal moves with RSD as the data vector does: in w, the change of the covariance's signal is
   compared with the data vector's (their difference reported against the change itself), and with RSD the
   covariance's w agrees with the data vector's better than without.

Usage: python cov_rsd.py [<out.npz>]   (the inputs' folder in PYCOSMOLIKE_DATA; about 1 minute at low accuracy)
"""
import json
import os
import sys

import numpy as np

from pycosmolike import Config, Likelihood, Model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.forecast import covariance_from_model, format_differences

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
BLOCKS = [("xi+", 0), ("xi-", 1), ("gammat", 2), ("w", 3)]
low = not os.environ.get("COV_FULL")

params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
tables = likelihood_tables(dict(params, mnu=0.0))


def data_vector(rsd):
    cfg = Config.roman_real(os.path.join(DATA, "dc1_real"))
    cfg.tracers.include_RSD_GG = rsd
    model = Model.from_config(cfg)
    model.update(params, tables)
    return model, np.array(model.compute_data_vector())


model_off, dv_off = data_vector(0)
model, dv = data_vector(1)
with_rsd = covariance_from_model(model, low=low)
print(format_differences(with_rsd.differences), flush=True)
r1 = {k: v.copy() for k, v in with_rsd.compute().items() if k in ("gaussian", "ssc", "cng", "total", "rows", "signal")}
model.activate()
r0 = covariance_from_model(model, low=low, choices={"rsd": False}).compute()

fails = []
for part in ("ssc", "cng"):
    same = np.array_equal(r0[part], r1[part])
    print(f"{part}: unchanged by RSD: {same}", flush=True)
    if not same:
        fails.append(f"RSD changes {part}")
rows = r1["rows"]
nbin = r1["signal"].shape[1]
shear = np.flatnonzero(rows[:, 0] <= 1)
idx = np.concatenate([np.arange(i*nbin, (i+1)*nbin) for i in shear])
same = np.array_equal(r0["gaussian"][np.ix_(idx, idx)], r1["gaussian"][np.ix_(idx, idx)])
print(f"cosmic shear's Gaussian block unchanged by RSD: {same}", flush=True)
if not same:
    fails.append("RSD changes cosmic shear's Gaussian block")
change = np.max(np.abs(r1["gaussian"] - r0["gaussian"]))/np.max(np.abs(r0["gaussian"]))
print(f"the Gaussian part's largest change: {change:.3g} of its largest entry", flush=True)

cfg = Config.roman_real(os.path.join(DATA, "dc1_real"))
like = Likelihood.from_config(cfg, model.layout)
sigma = np.sqrt(np.diag(np.asarray(like.cov)))
keep = np.asarray(like.mask, dtype=bool)
model.activate()
print("| Block | Signal against the data vector, with RSD | Without RSD | Change, data vector | Change, covariance's "
      "signal | Their difference |", flush=True)
print("|---|---|---|---|---|---|", flush=True)
results = {}
for name, probe in BLOCKS:
    sel = np.flatnonzero(rows[:, 0] == probe)
    entries = np.concatenate([np.arange(i*nbin, (i+1)*nbin) for i in sel])
    entries = entries[keep[entries]]
    s1 = r1["signal"].reshape(-1)[entries]
    s0 = r0["signal"].reshape(-1)[entries]
    e = sigma[entries]
    d1, d0 = np.max(np.abs(s1 - dv[entries])/e), np.max(np.abs(s0 - dv_off[entries])/e)
    c_dv = np.max(np.abs(dv[entries] - dv_off[entries])/e)
    c_cov = np.max(np.abs(s1 - s0)/e)
    both = np.max(np.abs((s1 - s0) - (dv[entries] - dv_off[entries]))/e)
    results[name] = (d1, d0, c_dv, c_cov, both)
    print(f"| {name} | {d1:.3g} | {d0:.3g} | {c_dv:.3g} | {c_cov:.3g} | {both:.3g} |", flush=True)
d1, d0, c_dv, c_cov, both = results["w"]
if results["gammat"][3] != 0 or results["xi+"][3] != 0 or results["xi-"][3] != 0:
    fails.append("RSD moves the covariance's signal outside w")
if not both < 0.25*c_dv:
    fails.append("the covariance's w does not move with RSD as the data vector's")
if len(sys.argv) > 1:
    np.savez(sys.argv[1], **{f"rsd_{k}": v for k, v in r1.items()}, **{f"norsd_{k}": r0[k] for k in r1})
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
