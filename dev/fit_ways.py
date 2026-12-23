"""The best fit of one noisy draw of DC1's vector by two ways, `fisher.best_fit` (Gauss-Newton steps) and
`fisher.coordinate_descent` (along the parameters, then along the principal components of the Fisher matrix's
inverse): the least chi^2, the distance between the two, and the vectors each computed.

The 31 parameters, their steps, and the challenge's priors, at DC1's assumed truth, with the challenge's covariance.

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA:
    python dev/fit_ways.py [real|fourier] [seed] [smooth]   (smooth: the vector made smooth in the parameters)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Likelihood, Model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.fisher import (DataVectorFunction, best_fit, coordinate_descent, fisher_matrix, forecast_steps, invert,
                                planned_derivatives)

COSMOLOGY = ("As_1e9", "ns", "H0", "omegab", "omegam")
SPACE = sys.argv[1] if len(sys.argv) > 1 else "fourier"
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 1
SHIFT_PRIOR, CALIBRATION_PRIOR = {"real": 0.003, "fourier": 0.002}[SPACE], 0.005
DATA, PARAMS = os.environ["PYCOSMOLIKE_DATA"], os.path.join(HERE, "..", "tests", "params")

with open(os.path.join(PARAMS, f"dc1_{SPACE}_assumed_truth.json")) as file:
    truth = json.load(file)
with open(os.path.join(PARAMS, "fisher_dc1_real.json")) as file:
    plan = json.load(file)
folder = os.path.join(DATA, "dc1_real") if SPACE == "real" else os.path.join(DATA, "fourier", "dc1_fourier")
layout = {} if SPACE == "real" else {"ggl_exclude": [[7, 0], [7, 1]]}
smooth = {"nonlimber_tolerance": 0, "source_edge": 3.99} if "smooth" in sys.argv else {}
config = Config.from_dataset(folder, "dc1.dataset", layout=layout, accuracy=smooth)
model = Model.from_config(config)
vector = DataVectorFunction(model, lambda p: likelihood_tables(p, kmax=5.0 if SPACE == "real" else 20.0, space=SPACE))
calls = [0]


def counted(point):
    calls[0] += 1
    return vector(point)


base = counted(truth)
like = Likelihood.from_config(config, model.layout)
keep = np.flatnonzero(like.mask)
noise = np.zeros(base.size)
noise[keep] = np.random.default_rng(SEED).multivariate_normal(np.zeros(keep.size), like.cov[np.ix_(keep, keep)])
data = base + noise
slopes = planned_derivatives(counted, truth, plan["ref_scale"], forecast_steps(plan), regression=COSMOLOGY, center=base)
matrix, names = fisher_matrix(slopes, like.cov, keep=keep)
priors = {n: (truth[n], SHIFT_PRIOR if "_DZ_S" in n else CALIBRATION_PRIOR) for n in names
          if "_DZ_S" in n or n.startswith("roman_M")}
spread = invert(matrix + np.diag([1/priors[n][1]**2 if n in priors else 0.0 for n in names]))
error = dict(zip(names, np.sqrt(np.diag(spread))))
print(f"{len(names)} parameters, {keep.size} entries; {calls[0]} vectors for the derivatives", flush=True)

calls[0], begun = 0, time.perf_counter()
fit = best_fit(counted, truth, {n: 0.1*error[n] for n in names}, data, like.cov, keep=keep, priors=priors,
               derivatives=slopes)
least = fit["chi2"] + fit["chi2_priors"]
print(f"best_fit: {least:.4f}, converged {fit['converged']}, {fit['iterations']} iterations, {calls[0]} vectors, "
      f"{time.perf_counter() - begun:.0f} s", flush=True)

precision = np.linalg.inv(like.cov[np.ix_(keep, keep)])


def objective(point):
    residual = (data - counted(point))[keep]
    return residual @ precision @ residual + sum(((point[n] - c)/s)**2 for n, (c, s) in priors.items())


calls[0], begun = 0, time.perf_counter()
down = coordinate_descent(objective, truth, error, components=spread, tolerance=1e-2, max_sweeps=12)
apart = {n: (down["params"][n] - fit["params"][n])/error[n] for n in names}
worst = max(apart, key=lambda n: abs(apart[n]))
print(f"coordinate_descent: {down['value']:.4f}, converged {down['converged']}, {down['sweeps']} sweeps, {calls[0]} "
      f"vectors, {time.perf_counter() - begun:.0f} s; from best_fit's point at most {apart[worst]:+.3f} of an error "
      f"({worst}); the values after each sweep {[round(v, 3) for v in down['history']]}", flush=True)
os._exit(0)
