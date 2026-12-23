"""The covariance's Gaussian part on the data vector's own spectra (`covariance_from_model`'s choice `spectra`
"model"), against the covariance layer's own (the default), at DC1's maximum-likelihood point (massless neutrinos;
low accuracy unless COV_FULL is set).

The covariance's `signal` (its Gaussian spectra projected on the angular bins) differs from the data vector by two
things: the spectra (the layer's own Limber integrals, non-Limber part, and RSD, on its own grids) and the projection
(the layer's bin-averaged operators against the vector's Legendre sums). With the vector's own spectra, what is left
is the projection.

1. The super-sample and connected parts unchanged, bit for bit (they read their own spectra); the Gaussian part
   changed.
2. The replaced spectra against the layer's own (the record), by block.
3. The signal against the data vector, by block, in units of DC1's error bars, with each choice; with the vector's
   spectra (printed: at low accuracy the projection dominates).
4. The effect on the covariance, as in `dev/cov_model.py`: the largest change in units of sqrt(C_ii C_jj), and for
   residuals drawn from the default covariance, the mean and spread of the change of the chi^2 and the
   Kullback-Leibler divergence, on DC1's mask.

Usage: python cov_spectra.py [<out.json>]   (the inputs' folder in PYCOSMOLIKE_DATA; about 2 minutes at low accuracy)
"""
import json
import os
import sys
import time

import numpy as np

from pycosmolike import Config, Likelihood, Model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.forecast import covariance_from_model

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
BLOCKS = [("xi+", 0), ("xi-", 1), ("gammat", 2), ("w", 3)]
low = not os.environ.get("COV_FULL")
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


def chi2_effect(A, B):
    """For residuals d ~ N(0, A): the mean and spread of d^T B^-1 d - d^T A^-1 d, and KL(N(0, A) || N(0, B))."""
    n = len(A)
    cb = np.linalg.cholesky(B)
    M = np.linalg.solve(cb.T, np.linalg.solve(cb, A))
    E = M - np.eye(n)
    logdet = 2*np.sum(np.log(np.diag(cb))) - 2*np.sum(np.log(np.diag(np.linalg.cholesky(A))))
    return np.trace(M) - n, np.sqrt(2*np.sum(E*E.T)), 0.5*(np.trace(M) - n + logdet)


params = dict(json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json"))), mnu=0.0)
cfg = Config.roman_real(os.path.join(DATA, "dc1_real"))
model = Model.from_config(cfg)
model.update(params, likelihood_tables(params))
dv = np.array(model.compute_data_vector())
tick = time.perf_counter()
own = {k: np.copy(v) for k, v in covariance_from_model(model, low=low).compute().items()
       if k in ("gaussian", "ssc", "cng", "total", "rows", "signal")}
t_own = time.perf_counter() - tick
model.activate()
tick = time.perf_counter()
mod = covariance_from_model(model, low=low, choices={"spectra": "model"}).compute()
t_mod = time.perf_counter() - tick
print(f"the covariance: {t_own:.1f} s with its own spectra, {t_mod:.1f} s with the vector's", flush=True)

# 1.
check("the super-sample and connected parts unchanged, bit for bit",
      np.array_equal(own["ssc"], mod["ssc"]) and np.array_equal(own["cng"], mod["cng"]))
check("the Gaussian part changed", not np.array_equal(own["gaussian"], mod["gaussian"]))

# 2.
record = mod["model_spectra"]
print(f"the vector's spectra below l = {record['lmax']} (zero below l = {record['lmin']}):", flush=True)
for block in ("ss", "gs", "gg"):
    r = record[block]
    print(f"  {block}: {r['pairs']} pairs, largest difference {r['largest_difference_of_the_largest']:.3g} of the "
          f"pair's largest; {r['largest_fraction_above_1e-3_of_the_largest']:.3g} fractional where above 1e-3 of it "
          f"(pair, l: {r['where_pair_and_ell']}; the largest difference at {r['where_of_the_largest_difference']})",
          flush=True)

# 3.
like = Likelihood.from_config(Config.roman_real(os.path.join(DATA, "dc1_real")), model.layout)
sigma = np.sqrt(np.diag(np.asarray(like.cov)))
keep = np.asarray(like.mask, dtype=bool)
rows = own["rows"]
nbin = own["signal"].shape[1]
out = {"low": low, "seconds": [t_own, t_mod], "record": record, "signal": {}}
print("| Block | Own spectra: signal against the vector | The vector's spectra |", flush=True)
print("|---|---|---|", flush=True)
for name, probe in BLOCKS:
    sel = np.flatnonzero(rows[:, 0] == probe)
    entries = np.concatenate([np.arange(i*nbin, (i+1)*nbin) for i in sel])
    entries = entries[keep[entries]]
    e = sigma[entries]
    d_own = float(np.max(np.abs(own["signal"].reshape(-1)[entries] - dv[entries])/e))
    d_mod = float(np.max(np.abs(mod["signal"].reshape(-1)[entries] - dv[entries])/e))
    out["signal"][name] = [d_own, d_mod]
    print(f"| {name} | {d_own:.3g} | {d_mod:.3g} |", flush=True)

# 4.
A, B = own["total"], mod["total"]
d = np.sqrt(np.abs(np.outer(np.diag(A), np.diag(A))))
largest = {part: float(np.max(np.abs(mod[part] - own[part])/d)) for part in ("gaussian", "total")}
mean, spread, kl = chi2_effect(A[np.ix_(keep, keep)], B[np.ix_(keep, keep)])
out.update(largest=largest, chi2={"mean": mean, "spread": spread, "kl": kl, "rows": int(keep.sum())})
print(f"the change, in units of sqrt(C_ii C_jj): Gaussian {largest['gaussian']:.3g}, total {largest['total']:.3g}; "
      f"on DC1's mask ({keep.sum()} rows): mean delta chi^2 {mean:.4g}, spread {spread:.4g}, KL {kl:.4g}",
      flush=True)
check("the covariance with the vector's spectra positive definite", np.linalg.eigvalsh(B).min() > 0)
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
