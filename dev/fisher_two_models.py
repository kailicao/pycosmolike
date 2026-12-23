"""Two models' Fisher derivatives side by side in one process, in the state modes "setup" (the default) and "swap"
(`pycosmolike.support.state`): the use the "swap" mode is for, measured.

The question a forecast asks: how much does RSD in clustering change DC1's constraints? Two models of DC1's real
space, with RSD (the configuration's default) and without (`tracers.include_RSD_GG` 0), take their derivatives in the
31 parameters of the Fisher paper (Cao et al. 2026) at its MAP point, by the plan `tests/fisher_table1.py` follows
with the biases' steps of `pycosmolike.fisher.forecast_steps`, from one function: at each step both models' vectors,
on the step's CAMB tables, computed once for both. So the two models alternate at every evaluation. The script
writes the derivatives (NPZ) and, per run, the time, the evaluations, and the errors on each parameter with DC1's
covariance file on its mask (every parameter free, the Gaussian priors on the photo-z shifts and shear calibrations).
`compare` reads the two modes' runs: the derivatives identical bit for bit, and the time saved.

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA (`dc1_real/`):
    python dev/fisher_two_models.py run <setup|swap> <out folder>
    python dev/fisher_two_models.py compare <out folder>
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, "..", "tests")


def run(mode, out):
    from pycosmolike.config import Config
    from pycosmolike.cosmology.camb_run import likelihood_tables
    from pycosmolike.fisher import (DataVectorFunction, forecast_steps, invert, planned_derivatives, read_covariance,
                                    to_sigma8)
    from pycosmolike.model import Model
    from pycosmolike.support import state
    data = os.environ["PYCOSMOLIKE_DATA"]
    inputs = json.load(open(os.path.join(TESTS, "params", "fisher_dc1_real.json")))
    # The Fisher paper's 31 parameters in the plan's order (tests/fisher_table1.py's), the five cosmological first.
    ALL = list(inputs["steps"])
    COSMOLOGY = ALL[:5]
    state.set_mode(mode)
    t0 = time.perf_counter()
    cfg_rsd = Config.roman_real(os.path.join(data, "dc1_real"))
    cfg_none = Config.roman_real(os.path.join(data, "dc1_real"))
    cfg_none.tracers.include_RSD_GG = 0
    with_rsd = DataVectorFunction(Model.from_config(cfg_rsd), lambda p: likelihood_tables(p, kmax=5.0))
    without = DataVectorFunction(Model.from_config(cfg_none), with_rsd.tables_at)  # The same tables, once.
    calls = {"n": 0}

    def both(params):
        calls["n"] += 1
        return np.concatenate([with_rsd(params), without(params)])

    setup = time.perf_counter() - t0
    point = inputs["point"]
    base = both(point)
    derivs = planned_derivatives(both, point, inputs["ref_scale"], {p: forecast_steps(inputs)[p] for p in ALL},
                                 regression=tuple(COSMOLOGY), center=base)
    seconds = time.perf_counter() - t0 - setup
    n = base.size//2
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, f"{mode}.npz"), base=base, **{k: v for k, v in derivs.items()})
    cov = read_covariance(os.path.join(data, "dc1_real", "cov_dc1"))["total"]
    keep = np.flatnonzero(np.loadtxt(os.path.join(data, "dc1_real", "dc1.mask"))[:, 1] != 0)
    inv = invert(cov[np.ix_(keep, keep)])
    names = ["sigma8"] + ALL[1:]
    priors = np.diag([1.0/inputs["prior_scale"][p]**2 if p.startswith(("roman_DZ_S", "roman_M")) else 0.0
                      for p in names])
    errors = {}
    for label, half in (("with RSD", slice(0, n)), ("without RSD", slice(n, 2*n))):
        D = to_sigma8({k: v[half] for k, v in derivs.items()}, inputs["dsigma8"])
        M = np.array([D[p][keep] for p in names])
        errors[label] = dict(zip(names, np.sqrt(np.diag(invert(M @ inv @ M.T + priors))).tolist()))
    record = {"mode": mode, "setup_s": setup, "derivatives_s": seconds, "evaluations": calls["n"],
              "switches": 2*calls["n"], "errors": errors}
    json.dump(record, open(os.path.join(out, f"{mode}.json"), "w"), indent=1)
    print(f"{mode}: setup {setup:.1f} s, derivatives {seconds:.1f} s over {calls['n']} evaluations "
          f"({2*calls['n']} switches)", flush=True)
    ratio = {p: errors["without RSD"][p]/errors["with RSD"][p] - 1 for p in names}
    worst = max(ratio, key=lambda p: abs(ratio[p]))
    print(f"errors without RSD against with: sigma8 {ratio['sigma8']:+.2%}, omegam {ratio['omegam']:+.2%}; "
          f"the largest {worst} {ratio[worst]:+.2%}", flush=True)


def compare(out):
    a, b = np.load(os.path.join(out, "setup.npz")), np.load(os.path.join(out, "swap.npz"))
    same = sorted(a.files) == sorted(b.files) and all(np.array_equal(a[k], b[k]) for k in a.files)
    ra, rb = json.load(open(os.path.join(out, "setup.json"))), json.load(open(os.path.join(out, "swap.json")))
    saved = ra["derivatives_s"] - rb["derivatives_s"]
    text = (f"derivatives identical in the two modes, bit for bit: {same}\n"
            f"setup: {ra['derivatives_s']:.1f} s; swap: {rb['derivatives_s']:.1f} s; saved {saved:.1f} s over "
            f"{ra['switches']} switches ({saved/max(ra['switches'], 1):.3f} s a switch)")
    print(text, flush=True)
    json.dump({"same": same, "setup_s": ra["derivatives_s"], "swap_s": rb["derivatives_s"],
               "switches": ra["switches"]}, open(os.path.join(out, "compare.json"), "w"), indent=1)
    return same


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        sys.exit(0 if compare(sys.argv[2]) else 1)
