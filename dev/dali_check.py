"""The chi^2 around DC1's real-space point: the model's own, the Fisher matrix's, and the one to second order (DALI).

Two parameters move, Omega_m and A_s, along the two axes of their Fisher ellipse, the others fixed: at each offset, the
chi^2 of the moved vector against the point's under the covariance given, beside `fisher.dali_chi2` with and without
the second derivatives. The offsets are in units of the error along the axis.

The point is tests/params/dc1_real_assumed_truth.json. The covariance of docs/checks/fisher.md's table is that of the
vector's own model there, at full accuracy with the choice neutrinos "cb".

Usage, from the top folder (the inputs' folder in PYCOSMOLIKE_DATA; one to two minutes on 2 threads):
    python dev/dali_check.py <covariance .npz, with a part "total"> [<mask file>]
"""
import json
import os
import sys

import numpy as np

from pycosmolike import Config, Model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.fisher import DataVectorFunction, dali_chi2, derivative, fisher_matrix, second_derivatives

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real")
FIRST_STEPS = {"omegam": 0.0025, "As_1e9": 0.025}
SECOND_STEPS = {"omegam": 0.01, "As_1e9": 0.1}
OFFSETS = (-8, -4, -2, 2, 4, 8)

point = json.load(open(os.path.join(HERE, "..", "tests", "params", "dc1_real_assumed_truth.json")))
total = np.load(sys.argv[1])["total"]
keep = np.loadtxt(sys.argv[2] if len(sys.argv) > 2 else os.path.join(DATA, "dc1.mask"))[:, 1] > 0.5
vector = DataVectorFunction(Model.from_config(Config.roman_real(DATA)), likelihood_tables)
center = np.array(vector(point))
first = {name: derivative(vector, point, name, step) for name, step in FIRST_STEPS.items()}
second = [second_derivatives(vector, point, {k: v*size for k, v in SECOND_STEPS.items()}, center=center)
          for size in (1, 0.5)]
F, names = fisher_matrix(first, total, keep=keep)
values, axes = np.linalg.eigh(F)
sub = total[np.ix_(keep, keep)]
print("| Axis | Offset (errors) | Omega_m | A_s 1e9 | Model | Fisher | Second order | with half the steps |")
print("|---|---|---|---|---|---|---|---|")
for axis, value in enumerate(values):
    for offset in OFFSETS:
        x = offset*axes[:, axis]/np.sqrt(value)
        moved = np.array(vector(dict(point, **{name: point[name] + v for name, v in zip(names, x)})))
        r = (moved - center)[keep]
        chi2 = [r @ np.linalg.solve(sub, r), dali_chi2(x, first, {}, total, keep=keep)]
        chi2 += [dali_chi2(x, first, s, total, keep=keep) for s in second]
        cells = [("long", "short")[axis], f"{offset:+d}", *(f"{point[n] + v:.4f}" for n, v in zip(names, x)),
                 *(f"{c:.4f}" for c in chi2)]
        print("| " + " | ".join(cells) + " |", flush=True)
os._exit(0)
