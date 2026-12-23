"""A footprint beyond the spherical cap: the covariance's settings `mask_cl`, the footprint's angular power
(`footprint_power`), at low accuracy (about 3 minutes; the inputs' folder in PYCOSMOLIKE_DATA, the borrowed code on
Python's path as tests/README.md says).

1. The cap's own power given as `mask_cl` gives the default covariance bit for bit.
2. A power whose monopole gives another area is refused.
3. Two antipodal caps of half the area each, an exact footprint that is not a cap: their mask is the sum of the two
   caps', w_L0 = w_L0(cap)(1 + (-1)^L), so C_L = 4 C_L(half cap) at even L and 0 at odd L, with the same area as the
   one cap. The covariance computes and is positive definite; the connected part is unchanged (it reads the area
   alone); the super-sample and Gaussian parts' changes are printed (the long mode's variance sums the footprint's
   power against P(L/chi), so two half-size caps move it either way, shell by shell).
4. The super-sample part is linear in the footprint's power at a fixed area: the footprint whose power is the mean of
   the one cap's and the two caps' gives the mean of their super-sample parts, within 1e-12 of its largest entry.

Usage: python footprint.py
"""
import json
import os

import numpy as np

from pycosmolike import Config, Likelihood, Model
from pycosmolike.covariance import Covariance, cap_mask
from pycosmolike.forecast import roman_dc1_settings

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
PARTS = ("gaussian", "ssc", "cng", "total")
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
cfg = Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset")
keep = np.flatnonzero(Likelihood.from_config(cfg, Model.from_config(cfg).layout).mask)


def covariance(mask_cl=None):
    s = roman_dc1_settings(params, low=True)
    if mask_cl is not None:
        s["mask_cl"] = mask_cl
    res = Covariance(s, DATA).compute()
    return {k: np.array(res[k]) for k in PARTS}, s


default, s = covariance()
area = s["area_deg2"]*(np.pi/180)**2
L = int(s["mask_ell_max"])

# 1.
explicit, unused = covariance(cap_mask(area, L))
check("the cap's power given explicitly: the default, bit for bit",
      all(np.array_equal(default[k], explicit[k]) for k in PARTS))

# 2.
try:
    covariance(cap_mask(1.1*area, L))
    check("a power of another area refused", False)
except ValueError as e:
    check("a power of another area refused", "area" in str(e))

# 3.
half = cap_mask(area/2, L)
two = np.where(np.arange(L+1) % 2 == 0, 4*half, 0.0)
print(f"two caps: monopole area {np.sqrt(4*np.pi*two[0]):.6g} sr against {area:.6g} sr", flush=True)
caps, unused = covariance(two)
eig = np.linalg.eigvalsh(caps["total"][np.ix_(keep, keep)])
check("two caps: the total positive definite", eig[0] > 0)
ratio = np.diag(caps["ssc"])[keep]/np.diag(default["ssc"])[keep]
print(f"two caps against one: super-sample diagonal ratio {ratio.min():.4f} to {ratio.max():.4f}", flush=True)
g = np.abs(np.diag(caps["gaussian"])[keep]/np.diag(default["gaussian"])[keep] - 1).max()
print(f"two caps against one: the Gaussian diagonal's largest change {g:.3g}", flush=True)
check("two caps: the connected part unchanged", np.array_equal(caps["cng"], default["cng"]))

# 4.
mixed, unused = covariance(0.5*(cap_mask(area, L) + two))
err = np.abs(mixed["ssc"] - 0.5*(default["ssc"] + caps["ssc"])).max()/np.abs(mixed["ssc"]).max()
print(f"the mean footprint's super-sample part against the parts' mean: {err:.3g} of its largest entry", flush=True)
check("the super-sample part linear in the footprint's power", err < 1e-12)
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
