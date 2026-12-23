"""The mock generator (`pycosmolike/mocks.py`) on DC1's real-space covariance at low accuracy (about 8 minutes; the
inputs' folder in PYCOSMOLIKE_DATA).

1. `mode_weights`: the weights sum to 1 and their squares to 1/nu, for nu from 0.3 to 30.
2. The low multipoles' part alone (2000 draws, l <= 300 drawn as measured spectra): its mean is the expectation
   (the mean of the offsets' squared z-scores within 5 standard errors of 1, the error of correlated entries,
   sqrt(2 tr R^2)/n with R their correlation matrix), and its variances are the closed-form
   `low_covariance`'s (every kept entry within 15%, the sampling error 3%).
3. The mocks without the super-sample mode (2000): the same against the Gaussian part; the clipped fraction of the
   remainder printed.
4. With the super-sample mode: the difference from the same seed without it has the `ssc` part's variance (its trace
   over the kept rows within 5 standard errors).
5. The chi^2 of the mocks under the Gaussian part, against that of Gaussian draws: mean, variance, and skewness, and
   the most skewed entries, printed (the measured spectra's Wishart statistics skew an entry where few modes dominate).

Usage: python mocks.py
"""
import json
import os
import time

import numpy as np

from pycosmolike import Config, Likelihood, Model
from pycosmolike.covariance import Covariance
from pycosmolike.forecast import roman_dc1_settings
from pycosmolike.mocks import MockGenerator, mode_weights

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
NMOCK = 2000
NAMES = ("xi+", "xi-", "gamma_t", "w")
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


# 1.
worst = 0.0
for nu in np.linspace(0.3, 30.0, 200):
    w = mode_weights(nu)
    worst = max(worst, abs(w.sum() - 1.0), 0.0 if nu <= 1 else abs((w**2).sum() - 1.0/nu))
check("mode_weights: the sum 1 and the squares' sum 1/nu", worst < 1e-12 and np.all(mode_weights(2.5) > 0))

params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
res = Covariance(roman_dc1_settings(params, low=True), DATA).compute()
cfg = Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset")
layout = Model.from_config(cfg).layout
keep = np.flatnonzero(Likelihood.from_config(cfg, layout).mask)
n = keep.size
probe = res["rows"][keep // res["signal"].shape[1], 0]  # Each row of the covariance holds nbin entries.
tick = time.perf_counter()
gen = MockGenerator(res)
print(f"the generator in {time.perf_counter() - tick:.1f} s; the remainder's clipped eigenvalues: "
      f"{gen.remainder_clipped:.2e} of its trace", flush=True)


def compare(draws, cov, what):
    d = draws[:, keep] - gen.mean[keep]
    variance = np.diag(cov)[keep]
    z2 = np.mean(NMOCK*d.mean(axis=0)**2/variance)
    R = cov[np.ix_(keep, keep)]/np.sqrt(np.outer(variance, variance))
    error = np.sqrt(2*np.sum(R**2))/n  # The mean squared z-score's standard error, for correlated entries.
    print(f"{what}: the offsets' mean squared z-score {z2:.3f} (its standard error {error:.3f})", flush=True)
    check(f"{what}: the mean is the expectation", abs(z2 - 1) < 5*error)
    ratio = d.var(axis=0, ddof=1)/variance
    for k, name in enumerate(NAMES):
        r = ratio[probe == k]
        if r.size:
            print(f"  {name}: variance ratio median {np.median(r):.4f}, range {r.min():.4f} to {r.max():.4f} "
                  f"({r.size} entries)", flush=True)
    check(f"{what}: the variances within 15%", np.all(np.abs(ratio - 1) < 0.15))
    return d


# 2.
tick = time.perf_counter()
low = gen.draw(NMOCK, seed=1, ssc=False, remainder=False)
print(f"{NMOCK} draws of the low part in {time.perf_counter() - tick:.1f} s", flush=True)
compare(low, gen.low_covariance, "the low multipoles' part against its closed form")

# 3.
tick = time.perf_counter()
mocks = gen.draw(NMOCK, seed=1, ssc=False)
print(f"{NMOCK} mocks in {time.perf_counter() - tick:.1f} s (sampling error of a variance ratio "
      f"{np.sqrt(2/(NMOCK - 1)):.3f})", flush=True)
d = compare(mocks, res["gaussian"], "the mocks against the Gaussian part")

# 4.
with_ssc = gen.draw(NMOCK, seed=1, ssc=True)
spread = (with_ssc[:, keep] - mocks[:, keep]).var(axis=0, ddof=1).sum()
expected = np.diag(res["ssc"])[keep].sum()
z = (spread - expected)/(expected*np.sqrt(2/(NMOCK - 1)))
print(f"the super-sample mode's variance: {spread/expected:.4f} of the ssc part's trace (z = {z:.2f})", flush=True)
check("the super-sample mode has the ssc part's variance", abs(z) < 5)

# 5.
gauss = res["gaussian"][np.ix_(keep, keep)]
inv = np.linalg.inv(gauss)
chi2 = np.einsum("ij,jk,ik->i", d, inv, d)
draws = np.random.default_rng(2).multivariate_normal(np.zeros(n), gauss, NMOCK)
chi2_g = np.einsum("ij,jk,ik->i", draws, inv, draws)


def skew(x):
    return np.mean((x - x.mean())**3)/x.std()**3


print(f"chi^2 of the mocks: mean {chi2.mean():.1f}, variance {chi2.var(ddof=1):.1f}, skewness {skew(chi2):.3f}; "
      f"of Gaussian draws: {chi2_g.mean():.1f}, {chi2_g.var(ddof=1):.1f}, {skew(chi2_g):.3f} (n = {n}; the chi^2 "
      f"distribution's skewness {np.sqrt(8/n):.3f})", flush=True)
skews = np.array([skew(d[:, i]) for i in range(n)])
for k, name in enumerate(NAMES):
    s = skews[probe == k]
    if s.size:
        print(f"  {name}: the entries' skewness, median {np.median(s):.3f}, largest {s.max():.3f}", flush=True)
print(f"  (a Gaussian's sampling error of a skewness {np.sqrt(6/NMOCK):.3f})", flush=True)
check("both chi^2 finite", np.isfinite(chi2).all() and np.isfinite(chi2_g).all())

print("PASS" if not fails else f"FAIL: {fails}")
