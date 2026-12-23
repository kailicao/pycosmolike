"""The option `layout.fourier_bands` (band centers or band averages in the Fourier vector), measured on DC1's Fourier
data (about 3 minutes; the inputs' folder in PYCOSMOLIKE_DATA; needs CAMB).

CosmoLike's Fourier vector takes each band's spectra at its log-centered multipole (`init_binning_fourier`), and its
covariance averages each band over its integer multipoles with weights 2l + 1 (`bandpower_operator_cov`); the option
"averages" gives the vector the covariance's bands.

1. `Layout.band_weights` equals the covariance's own band operator (the core's `bandpower_operator_cov`, through the
   package's bindings), bit for bit.
2. At the Fisher paper's Fourier maximum-likelihood point (the frozen references' tables), the two vectors' Delta chi^2
   under the challenge's covariance and each block's largest difference in error bars (printed); "centers" equals
   the frozen reference, bit for bit.
3. Which of the two the challenge's own Fourier data follow: the chi^2 of the data against each, at the challenge's
   input point (`params/dc1_fourier_assumed_truth.json`, CAMB run here): The smaller is the one the data were made
   with (printed, with the time of each vector).
4. A `.dataset` in Fourier space takes the centers, as the challenge's data were made, and `layout` can still choose
   the averages; a YAML configuration (`Config.roman_real`, here with `space` "fourier") keeps the averages.

Usage: python fourier_bands.py
"""
import json
import os
import time

import numpy as np

from pycosmolike import Config, Likelihood, Model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.covariance import Covariance

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


def config(bands):
    return Config.from_dataset(os.path.join(DATA, "fourier", "dc1_fourier"), "dc1.dataset",
                               layout={"ggl_exclude": [[7, 0], [7, 1]], "fourier_bands": bands},
                               twopoint={"adopt_limber_gs": 0, "adopt_limber_gg": 0})


models = {b: Model.from_config(config(b)) for b in ("centers", "averages")}
like = Likelihood.from_config(config("centers"), models["centers"].layout)
like.apply()
layout = models["centers"].layout

# 1.
ell, weights = layout.band_weights()
first, last = layout.band_limits()
ops = Covariance.__new__(Covariance)._covariance_bindings()
bands = ops.covariance_bandpower_operator(first=np.ascontiguousarray(first, dtype=np.int32),
                                          last=np.ascontiguousarray(last, dtype=np.int32), ell_min=2,
                                          nell=int(last[-1]) - 1)
check("the bands' weights equal the covariance's band operator", np.array_equal(bands[:, int(first[0]) - 2:], weights))
print(f"bands: {list(zip(first.tolist(), last.tolist()))}", flush=True)


def vector(bands, params, tables):
    m = models[bands]
    m.activate()
    m.update(params, tables)
    t = time.time()
    v = np.array(m.compute_data_vector(like.mask))
    return v, time.time() - t


def compare(a, b, what):
    d = (a - b)[like.mask > 0]
    dchi2 = float(d @ like.inv_cov_sqzd @ d)
    sigma = np.sqrt(np.diag(like.cov_sqzd))
    s = layout.starts.tolist() + [layout.ndata]
    kept = np.flatnonzero(like.mask > 0)
    blocks = []
    for name, lo, hi in zip(("C_EE", "C_gs", "C_gg"), s[:-1], s[1:]):
        sel = (kept >= lo) & (kept < hi)
        blocks.append(f"{name} {np.max(np.abs(d[sel])/sigma[sel]) if sel.any() else 0.0:.2f}")
    print(f"{what}: Delta chi^2 {dchi2:.2f}; largest difference in error bars: {', '.join(blocks)}", flush=True)
    return dchi2


# 2.
ml = json.load(open(os.path.join(HERE, "params", "dc1_fourier_ml.json")))
tables = dict(np.load(os.path.join(DATA, "fourier", "camb_ml_zref2.npz")))
centers, tc = vector("centers", ml, tables)
averages, ta = vector("averages", ml, tables)
check("centers: the frozen reference, bit for bit",
      np.array_equal(centers, np.load(os.path.join(HERE, "references", "fourier00.npy"))))
print(f"times of a vector: centers {tc:.2f} s, averages {ta:.2f} s", flush=True)
compare(averages, centers, "averages against centers at the maximum-likelihood point")

# 3.
truth = json.load(open(os.path.join(HERE, "params", "dc1_fourier_assumed_truth.json")))
tables = likelihood_tables(truth, kmax=20.0, space="fourier")
chi2 = {}
for b in ("centers", "averages"):
    v, _ = vector(b, truth, tables)
    chi2[b] = like.chi2(v)
print(f"the challenge's data at its input point: chi^2 {chi2['centers']:.2f} with centers, {chi2['averages']:.2f} with "
      f"averages ({like.mask.sum():.0f} entries kept): the data follow the "
      f"{min(chi2, key=chi2.get)}", flush=True)
check("both chi^2 finite", all(np.isfinite(list(chi2.values()))))

# 4.
folder = os.path.join(DATA, "fourier", "dc1_fourier")
check("a Fourier .dataset takes the centers",
      Config.from_dataset(folder, "dc1.dataset").layout.fourier_bands == "centers")
check("a Fourier .dataset with layout averages takes them",
      Config.from_dataset(folder, "dc1.dataset", layout={"fourier_bands": "averages"}).layout.fourier_bands
      == "averages")
check("a Fourier configuration from a dictionary keeps the averages",
      Config.from_dict({"layout": {"space": "fourier"}}).layout.fourier_bands == "averages")
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
