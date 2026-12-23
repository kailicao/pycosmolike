"""The likelihood whose covariance follows the point (`VaryingCovarianceLikelihood.from_model`), with the Gaussian
part's exact sums over multipoles (the default) and on nodes (the option `gaussian_nodes`): the time of each point's
covariance and the chi^2 and ln det C each gives, along a sequence of points as a chain or a Fisher run visits them.

The points: DC1's maximum-likelihood point (massless neutrinos, which the covariance's halo model requires), then
Omega_m + 0.02, A_s + 0.1e-9, the first source bin's photo-z shift + 0.02, and the first lens bin's b1 + 0.1, each
from the one before (so the last two keep the matter tables, `docs/checks/covariance.md`, The matter tables kept).
The theory at each point is the model's vector there; the data, DC1's.

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA (`dc1_real/`):
    python dev/varying_nodes.py <out.json> [--low] [--modes exact,nodes]
"""
import argparse
import json
import os
import time

import numpy as np

STEPS = [("ML point", {}), ("Omega_m + 0.02", {"omegam": 0.02}), ("A_s + 0.1e-9", {"As_1e9": 0.1}),
         ("DZ_S1 + 0.02", {"roman_DZ_S1": 0.02}), ("b1, lens bin 1, + 0.1", {"roman_B1_1": 0.1})]


def points(params):
    p = dict(params, mnu=0.0)
    out = []
    for label, move in STEPS:
        p = dict(p)
        for k, v in move.items():
            p[k] = p[k] + v
        out.append((label, p))
    return out


def main():
    from pycosmolike import Config, Likelihood, Model
    from pycosmolike.cosmology.camb_run import likelihood_tables
    from pycosmolike.likelihood import VaryingCovarianceLikelihood
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--low", action="store_true")
    ap.add_argument("--modes", default="exact,nodes")
    args = ap.parse_args()
    data = os.environ["PYCOSMOLIKE_DATA"]
    here = os.path.dirname(os.path.abspath(__file__))
    params = json.load(open(os.path.join(here, "..", "tests", "params", "dc1_real_ml.json")))
    cfg = Config.roman_real(os.path.join(data, "dc1_real"))
    model = Model.from_config(cfg)
    like = Likelihood.from_config(Config.roman_real(os.path.join(data, "dc1_real")), model.layout)
    sequence = [(label, p, likelihood_tables(p)) for label, p in points(params)]
    result = {"low": args.low, "steps": [s[0] for s in sequence], "modes": {}}
    for mode in args.modes.split(","):
        model.activate()
        varying = VaryingCovarianceLikelihood.from_model(like.data, model, like.mask, low=args.low,
                                                         gaussian_nodes=None if mode == "exact" else True)
        rows = []
        for label, p, t in sequence:
            model.activate()
            model.update(p, t)
            theory = np.array(model.compute_data_vector())
            tick = time.perf_counter()
            varying.update((p, t))
            seconds = time.perf_counter() - tick
            rows.append({"step": label, "seconds": seconds, "chi2": varying.chi2(theory), "logdet": varying.logdet,
                         "smallest_eigenvalue": varying.smallest_eigenvalue})
            print(f"{mode} | {label} | {seconds:.1f} s | chi2 {rows[-1]['chi2']:.6f} | ln det C "
                  f"{varying.logdet:.6f}", flush=True)
        result["modes"][mode] = rows
        json.dump(result, open(args.out, "w"), indent=1)
    if {"exact", "nodes"} <= set(result["modes"]):
        for a, b in zip(result["modes"]["exact"], result["modes"]["nodes"]):
            print(f"{a['step']}: nodes - exact: chi2 {b['chi2'] - a['chi2']:.3g}, ln det C "
                  f"{b['logdet'] - a['logdet']:.3g}; time {b['seconds']:.1f} s against {a['seconds']:.1f} s",
                  flush=True)


if __name__ == "__main__":
    main()
