"""The covariance's named accuracies, `low=True` and `low="middle"`, against full accuracy, on DC1's survey: what each
does to a forecast's errors, in three parameters with the others fixed and in all 31 with the challenge's priors, and to
the variances.

  1. "middle": every error within 0.3% of full accuracy's, and the variances within 1%.
  2. True: the error of omegam, printed (it is not for results).
  3. An unknown name is refused; in Fourier space, "middle" has no nodes.

Usage: python cov_accuracy.py [real|fourier]   (the inputs' folder in PYCOSMOLIKE_DATA; needs CAMB; about 4 minutes on
4 threads in real space, half of them the derivatives)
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
from pycosmolike.fisher import DataVectorFunction, fisher_matrix, forecast_steps, invert, planned_derivatives
from pycosmolike.forecast import covariance_from_model

SPACE = sys.argv[1] if len(sys.argv) > 1 else "real"
B = os.environ["PYCOSMOLIKE_DATA"]
COSMOLOGY = ("As_1e9", "ns", "H0", "omegab", "omegam")
SHIFT_PRIOR, CALIBRATION_PRIOR = {"real": 0.003, "fourier": 0.002}[SPACE], 0.005
fails = []


def check(what, ok):
    print(f"{what}: {'ok' if ok else 'FAIL'}", flush=True)
    if not ok:
        fails.append(what)


def read(name):
    with open(os.path.join(HERE, "params", name)) as file:
        return json.load(file)


def tables_at(point):
    return likelihood_tables(point, kmax=5.0 if SPACE == "real" else 20.0, space=SPACE)


point, plan = dict(read(f"dc1_{SPACE}_assumed_truth.json"), mnu=0.0), read("fisher_dc1_real.json")
folder = os.path.join(B, "dc1_real") if SPACE == "real" else os.path.join(B, "fourier", "dc1_fourier")
layout = {} if SPACE == "real" else {"ggl_exclude": [[7, 0], [7, 1]]}
config = Config.from_dataset(folder, "dc1.dataset", layout=layout)
model = Model.from_config(config)
keep = np.flatnonzero(Likelihood.from_config(config, model.layout).mask)
slopes = planned_derivatives(DataVectorFunction(model, tables_at), point, plan["ref_scale"], forecast_steps(plan),
                             regression=COSMOLOGY)


def errors(cov, chosen=None):
    matrix, names = fisher_matrix({n: slopes[n] for n in chosen or slopes}, cov, keep=keep)
    priors = [0.0 if chosen else 1/SHIFT_PRIOR**2 if "_DZ_S" in n else 1/CALIBRATION_PRIOR**2 if n.startswith("roman_M")
              else 0.0 for n in names]
    return dict(zip(names, np.sqrt(np.diag(invert(matrix + np.diag(priors))))))


tables, total, seconds = tables_at(point), {}, {}
for low in (True, "middle", False):
    model.activate()
    model.update(point, tables)
    cov = covariance_from_model(model, point, tables, low=low)
    start = time.perf_counter()
    total[low] = cov.compute(space=SPACE)["total"]
    seconds[low] = time.perf_counter() - start
    check(f"low={low!r}: nodes only in real space's middle accuracy",
          (cov.settings.get("gaussian_nodes") is not None) == (low == "middle" and SPACE == "real"))
THREE = ("omegam", "As_1e9", "roman_B1_1")
full = {None: errors(total[False]), THREE: errors(total[False], THREE)}
for low in (True, "middle"):
    ratio = {chosen: {n: v/full[chosen][n] for n, v in errors(total[low], chosen).items()} for chosen in (None, THREE)}
    worst = max((abs(v - 1), n) for part in ratio.values() for n, v in part.items())
    variances = np.diag(total[low])[keep]/np.diag(total[False])[keep]
    line = (f"low={low!r}, {seconds[low]:.0f} s against {seconds[False]:.0f} s: the error of omegam by "
            f"{ratio[THREE]['omegam']:.4f} in three parameters, {ratio[None]['omegam']:.4f} in {len(slopes)}; at most "
            f"{worst[0]:.4f} off ({worst[1]}); the variances by {variances.min():.4f} to {variances.max():.4f}")
    if low == "middle":
        check(line, worst[0] < 3e-3 and np.max(np.abs(variances - 1)) < 0.01)
    else:
        print(line, flush=True)
try:
    covariance_from_model(model, point, tables, low="fine")
except ValueError as error:
    check(f"an unknown name refused ({error})", "middle" in str(error))
else:
    check("an unknown name refused", False)
print("PASS" if not fails else f"FAIL ({len(fails)}: {fails})", flush=True)
sys.stdout.flush()
os._exit(bool(fails))
