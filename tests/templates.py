"""Systematics templates (`pycosmolike/templates.py`) on DC1's covariance and mask (a few seconds; the inputs' folder in
PYCOSMOLIKE_DATA).

1. `apply` adds sum_i A_i T_i; `amplitudes` reads `<prefix><name>`, a missing one at its prior mean.
2. Analytic marginalization: for three templates with Gaussian priors, the chi^2 of a residual under the marginalized
   covariance equals the minimum over the amplitudes of the chi^2 with the templates and the priors' terms, within
   1e-9 relative (Woodbury's identity).
3. A template with a prior sigma of zero leaves the covariance unchanged, bit for bit.
4. Multiplicative templates: `apply` gives t (1 + sum_i A_i M_i), equal to `at(t)`'s additive templates applied to t;
   marginalizing them directly is refused.

Usage: python templates.py
"""
import os

import numpy as np

from pycosmolike import Config, Likelihood, Model
from pycosmolike.templates import Templates

DATA = os.environ["PYCOSMOLIKE_DATA"]
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


cfg = Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset")
layout = Model.from_config(cfg).layout
like = Likelihood.from_config(cfg, layout)
keep = np.flatnonzero(like.mask)
n = layout.ndata
rng = np.random.default_rng(3)
sigma_d = np.sqrt(np.diag(like.cov))
vectors = rng.standard_normal((3, n))*sigma_d  # templates of an error bar's size
mu, sig = np.array([0.1, -0.2, 0.0]), np.array([0.5, 2.0, 0.3])
tp = Templates(vectors, names=["PSF_ALPHA", "STAR_W", "ADD_C"], prior_mean=mu, prior_sigma=sig)

# 1.
theory = rng.standard_normal(n)*sigma_d
a = np.array([1.0, 2.0, 3.0])
check("apply", np.array_equal(tp.apply(theory, a), theory + a @ vectors))
check("amplitudes, a missing one at its prior mean",
      np.array_equal(tp.amplitudes({"roman_PSF_ALPHA": 1.5, "roman_ADD_C": 2.0}, "roman_"), [1.5, -0.2, 2.0]))

# 2.
residual = (rng.standard_normal(n)*sigma_d)[keep]
shift, marg = tp.marginalized(like.cov)
C = like.cov[np.ix_(keep, keep)]
M = marg[np.ix_(keep, keep)]
r = residual - shift[keep]
chi2_marg = r @ np.linalg.solve(M, r)
T = vectors[:, keep]
Ci = np.linalg.inv(C)
F = T @ Ci @ T.T + np.diag(1/sig**2)  # minimize (res - A T)^T C^-1 (res - A T) + sum (A - mu)^2/sigma^2
b = T @ Ci @ residual + mu/sig**2
best = np.linalg.solve(F, b)
d = residual - best @ T
chi2_min = d @ Ci @ d + np.sum((best - mu)**2/sig**2)
print(f"chi^2 under the marginalized covariance {chi2_marg:.6f}, minimum over the amplitudes {chi2_min:.6f}",
      flush=True)
check("analytic marginalization: Woodbury's identity", abs(chi2_marg/chi2_min - 1) < 1e-9)

# 3.
zero = Templates(vectors[:1], prior_sigma=np.array([0.0]))
check("a prior sigma of zero leaves the covariance unchanged", np.array_equal(zero.marginalized(like.cov)[1], like.cov))

# 4.
mult = Templates(rng.standard_normal((2, n))*0.01, prior_sigma=np.array([1.0, 1.0]), multiplicative=True)
b = np.array([0.5, -1.5])
check("multiplicative: apply", np.array_equal(mult.apply(theory, b), theory*(1.0 + b @ mult.vectors)))
same = np.allclose(mult.at(theory).apply(theory, b), mult.apply(theory, b), rtol=1e-14, atol=0)
check("multiplicative: equal to at(t)'s additive templates", same)
try:
    mult.marginalized(like.cov)
    check("multiplicative: marginalizing directly refused", False)
except ValueError:
    check("multiplicative: marginalizing directly refused", True)
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
