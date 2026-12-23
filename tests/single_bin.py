"""One tomographic bin of cosmic shear on the full sky, without noise, with one amplitude A: the case where the
measured power spectra follow the Wishart distribution exactly and the bias of each treatment of the covariance is
known in closed form. The covariance, its mocks, and the likelihood whose covariance follows the point must recover it.

With T_l = A C_l, a band's estimate has mean A m_b and variance A^2 V_b, V_b = sum_l w_l^2 2 C_l^2/(2l + 1). With
v_b = V_b/m_b^2, S = sum_b 1/v_b, and B bands, the best fit of A = 1 has the bias, to first order in 1/S:

    the covariance at the true A                     0
    the covariance at the last best fit, iterated    0   (the amplitude leaves the fit: an identity)
    the covariance at A, without ln det C            (B - 1)/S
    the covariance at A, with ln det C               -1/S

  1. The Gaussian part against V_b, and its bands uncorrelated.
  2. The mocks' mean and covariance, and their skewness against the Wishart's, sum_l w_l^3 8 C_l^3/(2l + 1)^2.
  3. The biases over the mocks, each within 4 of its own standard errors and 5% of the largest. The estimates are
     compared mock by mock with the first treatment's, whose scatter they share.
  4. On some mocks, `VaryingCovarianceLikelihood` minimized over A, and `best_fit` with the covariance iterated: the
     closed forms' best fits.

Usage: python single_bin.py [mocks, 20000 by default]   (the inputs' folder in PYCOSMOLIKE_DATA; about 1 minute)
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.fisher import best_fit
from pycosmolike.forecast import covariance_from_model
from pycosmolike.likelihood import VaryingCovarianceLikelihood
from pycosmolike.mocks import MockGenerator

NMOCK = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
BANDS, L_MIN, L_MAX = 12, 10, 100
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


with open(os.path.join(HERE, "params", "dc1_real_ml.json")) as file:
    point = dict(json.load(file), mnu=0.0)
config = Config.roman_real(os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real"))
config.layout.update({"space": "fourier", "l_min": L_MIN, "l_max": L_MAX, "n_cl": BANDS})
model = Model.from_config(config)
tables = likelihood_tables(point, kmax=20.0, space="fourier")
model.update(point, tables)
survey = {"area_deg2": 4*np.pi*np.degrees(1.0)**2*(1 - 1e-14), "lens_density_arcmin2": [5.0]*8,
          "source_density_arcmin2": [1e9]*8, "sigma_e_component": [0.26]*8}  # No noise to speak of.
cov = covariance_from_model(model, point, tables, survey=survey, low=True)
row = np.array([[0, 15, 15]], dtype=np.int32)  # The last source bin's E-mode auto-spectrum.
result = cov.compute(rows=row)
gaussian, mean = result["gaussian"], np.asarray(result["signal"]).ravel()

# 1.
low = np.asarray(result["ell"]) <= L_MAX
ell = np.asarray(result["ell"], dtype=float)[low]
operators = np.asarray(result["operators"])[0]
check("no band reads beyond the last multipole", not np.any(operators[:, ~low]))
weights, power = operators[:, low], np.asarray(result["field_spectra"])[low, 15, 15]
variance = weights**2 @ (2*power**2/(2*ell + 1))
check("the Gaussian part against the full sky's variance",
      np.allclose(gaussian, np.diag(variance), rtol=1e-7, atol=1e-7*variance.min()))

# 2.
generator = MockGenerator(result, l_split=L_MAX)
draws = generator.draw(NMOCK, seed=20261222, ssc=False, remainder=False)
error = np.sqrt(variance/NMOCK)
check("the mocks' mean", np.all(np.abs(draws.mean(axis=0) - mean) < 4.5*error))
ratio = draws.var(axis=0, ddof=1)/variance
check(f"the mocks' variances, from {ratio.min():.3f} to {ratio.max():.3f} of the exact",
      np.all(np.abs(ratio - 1) < 4.5*np.sqrt(2.4/NMOCK)))
skewness = np.mean((draws - draws.mean(axis=0))**3, axis=0)
exact = weights**3 @ (8*power**3/(2*ell + 1)**2)
check("the mocks' skewness against the Wishart's", np.all(np.abs(skewness - exact) < 5*np.sqrt(15/NMOCK)*variance**1.5))

# 3.
d, v = draws/mean, variance/mean**2
S = np.sum(1/v)
fixed = (d/v).sum(axis=1)/S
square, single = (d**2/v).sum(axis=1), (d/v).sum(axis=1)
without = square/single
with_det = 2*square/(single + np.sqrt(single**2 + 4*square*BANDS))
largest = (BANDS - 1)/S
for name, fit, expected in (("without ln det C", without, largest), ("with ln det C", with_det, -1/S)):
    difference = fit - fixed
    off, spread = difference.mean() - expected, difference.std()/np.sqrt(NMOCK)
    check(f"{name}: a bias of {difference.mean():.2e} against {expected:.2e}, in errors of A "
          f"{difference.mean()*np.sqrt(S):.3f}", abs(off) < 4*spread + 0.05*largest)
check(f"the true covariance: {fixed.mean() - 1:.1e}, scatter over the error {fixed.std()*np.sqrt(S):.3f}",
      abs(fixed.mean() - 1) < 4/np.sqrt(S*NMOCK) and abs(fixed.std()*np.sqrt(S) - 1) < 4/np.sqrt(2*NMOCK))

# 4.
worst = 0.0
for m in range(5):
    like = VaryingCovarianceLikelihood(draws[m], lambda A: A**2*gaussian, SimpleNamespace(ndata=BANDS))
    for det, closed in ((True, with_det[m]), (False, without[m])):
        def minus_two_ln(A):
            like.update(A)
            return like.chi2(A*mean) + det*like.logdet
        best = minimize_scalar(minus_two_ln, bracket=(0.9, 1.1), tol=1e-10).x
        worst = max(worst, abs(best - closed))
    iterated = best_fit(lambda p: p["A"]*mean, {"A": 1.3}, {"A": 0.01}, draws[m], lambda p: p["A"]**2*gaussian,
                        tolerance=1e-8)
    worst = max(worst, abs(iterated["params"]["A"] - fixed[m]) if iterated["converged"] else np.inf)
check(f"the likelihood's best fits against the closed forms, within {worst:.1e}", worst < 1e-6)

print("FAIL: " + str(fails) if fails else "PASS", flush=True)
sys.stdout.flush()
os._exit(1 if fails else 0)
