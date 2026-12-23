"""The covariance's Fourier bands (`covariance_from_model`'s choice `fourier_bands`; the setting `fourier_bands` of
`Covariance`): band averages, as the C's covariance has them, or the spectra held at each band's center, as the C's
vector has them, on DC1's Fourier model at the challenge's input point (massless neutrinos; low accuracy; about a
minute and a half).

1. `Covariance.band_centers_hold` on a power law l^-1.3: every multipole of a band takes the law's value at the
   band's center, within 3e-4 (the linear interpolation in ln l between two integers, largest at the first band, near
   l = 31; measured 1.4e-4).
2. The choice "model" follows the vector's `layout.fourier_bands`: with the vector on averages it equals "averages",
   and with the vector at the centers it equals "centers", bit for bit.
3. "centers" against "averages": the connected part unchanged, bit for bit (it reads its own spectra at the bands'
   nodes); the Gaussian part and the super-sample part's mean signal held at the centers, so both change (their
   changes on the diagonal printed); the total positive definite.
4. An unknown value is refused.
5. `VaryingCovarianceLikelihood.from_model` on the Fourier model (the vector at the centers): its covariance is the
   Fourier one of item 2, ln det C bit for bit with a likelihood given that matrix; the option `gaussian_nodes`
   refused (real space only).

Usage: python cov_bands.py   (the inputs' folder in PYCOSMOLIKE_DATA)
"""
import json
import os

import numpy as np

from pycosmolike import Config, Likelihood, Model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.covariance import Covariance
from pycosmolike.forecast import covariance_from_model
from pycosmolike.layout import band_centers
from pycosmolike.likelihood import VaryingCovarianceLikelihood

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


# 1.
first = np.rint(np.geomspace(30, 4001, 16)).astype(int)
settings = {"band_centers": band_centers(30, 4000, 15), "band_first": first[:-1], "band_last": first[1:] - 1}
ell = np.arange(2, 4002, dtype=float)
held = Covariance.band_centers_hold(ell, settings)(ell**-1.3)
worst = 0.0
for c, lo, hi in zip(settings["band_centers"], settings["band_first"], settings["band_last"]):
    worst = max(worst, np.abs(held[lo - 2:hi - 1]/c**-1.3 - 1).max())
check(f"the hold gives the law at each center (within {worst:.1e})", worst < 3e-4)

# 2. and 3.
point = dict(json.load(open(os.path.join(HERE, "params", "dc1_fourier_assumed_truth.json"))), mnu=0.0)
tables = likelihood_tables(point, kmax=20.0, space="fourier")
result = {}
for vector in ("averages", "centers"):
    model = Model.from_config(config(vector))
    model.update(point, tables)
    for choice in ("model", "averages", "centers"):
        if vector == "centers" and choice != "model":
            continue
        model.activate()
        result[vector, choice] = covariance_from_model(model, low=True,
                                                       choices={"fourier_bands": choice}).compute(space="fourier")
check("'model' with the vector on averages equals 'averages', bit for bit",
      all(np.array_equal(result["averages", "model"][k], result["averages", "averages"][k])
          for k in ("gaussian", "ssc", "cng", "total")))
check("'model' with the vector at the centers equals 'centers', bit for bit",
      all(np.array_equal(result["centers", "model"][k], result["averages", "centers"][k])
          for k in ("gaussian", "ssc", "cng", "total")))
a, c = result["averages", "averages"], result["averages", "centers"]
check("the connected part unchanged by the bands, bit for bit", np.array_equal(a["cng"], c["cng"]))
for part in ("gaussian", "ssc", "total"):
    d = np.abs(np.diag(c[part])/np.diag(a[part]) - 1)
    print(f"the {part} diagonal, centers against averages: median {np.median(d):.2e}, largest {d.max():.2e}",
          flush=True)
change = np.abs(np.diag(c["gaussian"])/np.diag(a["gaussian"]) - 1)
check("the Gaussian part changed", change.max() > 0)
check("the total with centers positive definite", np.linalg.eigvalsh(np.asarray(c["total"]))[0] > 0)

# 4.
try:
    model.activate()
    covariance_from_model(model, low=True, choices={"fourier_bands": "edges"})
    check("an unknown value refused", False)
except ValueError:
    check("an unknown value refused", True)

# 5.
model.activate()
like = Likelihood.from_config(config("centers"), model.layout)
made = VaryingCovarianceLikelihood.from_model(like.data, model, like.mask, low=True)
made.update((point, tables))
given = VaryingCovarianceLikelihood(like.data, lambda p: result["centers", "model"]["total"], model.layout, like.mask)
given.update(None)
check("from_model on the Fourier model: its Fourier covariance (ln det C bit for bit)", made.logdet == given.logdet)
try:
    VaryingCovarianceLikelihood.from_model(like.data, model, like.mask, low=True, gaussian_nodes=True)
    check("from_model on the Fourier model: gaussian_nodes refused", False)
except ValueError:
    check("from_model on the Fourier model: gaussian_nodes refused", True)
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
