"""The realization generator (`pycosmolike/realizations.py`) on DC1's covariance at low accuracy (about 2 minutes; the
inputs' folder in PYCOSMOLIKE_DATA).

1. The super-sample part's factors: `ssc_shell` diag(`ssc_weight`) `ssc_shell`^T equals `ssc` within 1e-12 of its
   largest entry.
2. `draw`: the same seed gives the same draws; the chi^2 of 4000 draws under the total covariance, on the rows DC1's
   mask keeps, has the mean n within 5 of its standard errors, and the variance 2n within 5 of its (a rough one,
   from the chi^2 distribution's fourth moment).
3. `draw_parts`: the same for draws made from the parts, with the long mode drawn per shell; the draws' super-sample
   part has the covariance of the `ssc` part (its trace on the kept rows within 5 standard errors).
4. `sample_covariance`: the Hartlap factor (nsim - n - 2)/(nsim - 1), and the sample covariance's inverse, so
   rescaled, gives a mean chi^2 of new draws within 5 standard errors of n.

Usage: python realizations.py
"""
import json
import os

import numpy as np

from pycosmolike import Config, Likelihood, Model
from pycosmolike.covariance import Covariance
from pycosmolike.forecast import roman_dc1_settings
from pycosmolike.realizations import draw, draw_parts, sample_covariance

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ["PYCOSMOLIKE_DATA"]
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
res = Covariance(roman_dc1_settings(params, low=True), DATA).compute()
cfg = Config.from_dataset(os.path.join(DATA, "dc1_real"), "dc1.dataset")
layout = Model.from_config(cfg).layout
mask = Likelihood.from_config(cfg, layout).mask
keep = np.flatnonzero(mask)
n = keep.size
total = res["total"][np.ix_(keep, keep)]
inv = np.linalg.inv(total)
mean = np.zeros(layout.ndata)

# 1.
ssc = (res["ssc_shell"]*res["ssc_weight"]) @ res["ssc_shell"].T
err = np.abs(ssc - res["ssc"]).max()/np.abs(res["ssc"]).max()
print(f"the factors against ssc: {err:.3g} of its largest entry", flush=True)
check("ssc = shell diag(weight) shell^T", err < 1e-12)


def chi2_stats(draws, what):
    d = draws[:, keep]
    chi2 = np.einsum("ij,jk,ik->i", d, inv, d)
    N = len(chi2)
    m, v = chi2.mean(), chi2.var(ddof=1)
    zm = (m - n)/np.sqrt(2*n/N)
    zv = (v - 2*n)/np.sqrt((48*n + 8*n*n)/N)  # var of the sample variance of chi^2_n: (mu4 - sigma^4)/N
    print(f"{what}: {N} draws, mean chi^2 {m:.2f} (n = {n}, {zm:+.2f} sigma), variance {v:.1f} ({zv:+.2f} sigma)",
          flush=True)
    return abs(zm) < 5 and abs(zv) < 5


# 2.
a = draw(mean, res["total"], 4000, seed=1, mask=mask)
check("draw: the same seed, the same draws", np.array_equal(a, draw(mean, res["total"], 4000, seed=1, mask=mask)))
check("draw: the masked rows at the mean", np.all(a[:, mask == 0] == 0))
check("draw: chi^2 mean and variance", chi2_stats(a, "draw"))

# 3.
parts = draw_parts(mean, res, 4000, seed=2, mask=mask)
check("draw_parts: chi^2 mean and variance", chi2_stats(parts["draws"], "draw_parts"))
s = parts["super_sample"][:, keep]
tr_ref = np.trace(res["ssc"][np.ix_(keep, keep)])
tr = np.mean(np.sum(s*s, axis=1))
se = np.std(np.sum(s*s, axis=1), ddof=1)/np.sqrt(len(s))
print(f"draw_parts: the super-sample part's mean squared norm {tr:.4g} against tr(ssc) {tr_ref:.4g} "
      f"({(tr - tr_ref)/se:+.2f} standard errors)", flush=True)
check("draw_parts: the super-sample part's covariance", abs(tr - tr_ref) < 5*se)

# 4.
nsim = 4*n
sims = draw(mean, res["total"], nsim, seed=3, mask=mask)[:, keep]
sc = sample_covariance(sims)
check("sample_covariance: the Hartlap factor", sc["hartlap"] == (nsim - n - 2)/(nsim - 1))
inv_hat = sc["hartlap"]*np.linalg.inv(sc["cov"])
new = draw(mean, res["total"], 4000, seed=4, mask=mask)[:, keep]
chi2 = np.einsum("ij,jk,ik->i", new, inv_hat, new)
# The mean is n up to the sample covariance's own noise (one realization of it): compare with that noise's
# expected size, sqrt(2 n^2/(nsim - n)) for a Wishart inverse, plus the draws' own.
se = np.sqrt(2*n/len(chi2) + 2*n*n/(nsim - n))
print(f"sample_covariance: {nsim} simulations, Hartlap {sc['hartlap']:.4f}; mean chi^2 of new draws {chi2.mean():.2f} "
      f"({(chi2.mean() - n)/se:+.2f} standard errors)", flush=True)
check("sample_covariance: the rescaled inverse's mean chi^2", abs(chi2.mean() - n) < 5*se)
print("PASS" if not fails else f"FAIL: {fails}", flush=True)
os._exit(0 if not fails else 1)
