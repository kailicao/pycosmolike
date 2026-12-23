"""DC1's posterior three ways: sampled with Cobaya, by the Fisher matrix, and with the data vector to second order
(`fisher.dali_samples`), for the 31 parameters with the challenge's priors on the photo-z shifts and calibrations.

The data are the model's own vector at DC1's assumed truth, so that the best fit is the truth, and the covariance is one
given. Five commands, in this order, each with the space (real or fourier) first:

    python dev/posterior_check.py real setup <folder> <covariance .npz with a part "total">
    python dev/posterior_check.py real second <folder> <worker> <workers>
    python dev/posterior_check.py real chain <folder> <seed>
    python dev/posterior_check.py real weigh <folder> <worker> <workers> <samples in all>
    python dev/posterior_check.py real compare <folder>

`setup` writes the dataset, the first derivatives, and the Fisher matrix's proposal (3 minutes); `second` computes the
second derivatives of the 496 pairs, one share for each worker (2,000 vectors in all: 15 minutes on one thread);
`chain` runs one Cobaya chain until it is stopped, so start as many as there are cores, each on one thread;
`weigh` computes the true chi^2 at samples of the second-order posterior (about 3 seconds each), which then stand for
the true posterior with the weights exp((chi^2 of second order - true)/2), an answer that rests on no chain;
`compare` reads what is there. It needs CAMB and, for the chains, Cobaya; the inputs' folder is in PYCOSMOLIKE_DATA.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike import Config, Model
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.fisher import (DataVectorFunction, dali_chi2, dali_samples, derivative, fisher_matrix, invert,
                                second_derivatives)

SPACE, COMMAND, FOLDER = sys.argv[1], sys.argv[2], os.path.join(os.path.abspath(sys.argv[3]), sys.argv[1])
DATA = os.environ["PYCOSMOLIKE_DATA"]
SOURCE = os.path.join(DATA, "dc1_real") if SPACE == "real" else os.path.join(DATA, "fourier", "dc1_fourier")
PAIRS = {} if SPACE == "real" else {"ggl_exclude": [[7, 0], [7, 1]]}
SHIFT_PRIOR, CALIBRATION_PRIOR = {"real": 0.003, "fourier": 0.002}[SPACE], 0.005
FLAT = {"omegam": (0.05, 0.7), "As_1e9": (0.3, 6.0), "ns": (0.6, 1.4), "H0": (35, 120), "omegab": (0.01, 0.12)}
STEPS = {"omegam": 0.004, "As_1e9": 0.05, "ns": 0.005, "H0": 1.0, "omegab": 0.002}
SECOND_STEP = 0.7  # In units of the parameter's error.

with open(os.path.join(HERE, "..", "tests", "params", f"dc1_{SPACE}_assumed_truth.json")) as file:
    point = json.load(file)
nuisance = [name for name in point if name.startswith("roman_")]
STEPS.update({name: 0.001 if "_DZ_" in name else 0.002 if "_M" in name else 0.05 if "_A1_" in name else 0.01
              for name in nuisance})
names = list(STEPS)


def prior_width(name):
    return SHIFT_PRIOR if "_DZ_S" in name else CALIBRATION_PRIOR if name.startswith("roman_M") else None


prior = np.diag([0.0 if prior_width(name) is None else prior_width(name)**-2 for name in names])


def vector_function(folder, dataset):
    model = Model.from_config(Config.from_dataset(folder, dataset, layout=PAIRS))
    return DataVectorFunction(model, lambda p: likelihood_tables(p, kmax=5.0, space=SPACE))


def finish():
    sys.stdout.flush()
    os._exit(0)


def setup():
    os.makedirs(FOLDER, exist_ok=True)
    f = vector_function(SOURCE, "dc1.dataset")
    base = np.array(f(point))
    np.savetxt(f"{FOLDER}/truth.modelvector", np.c_[np.arange(base.size), base], fmt="%d %.17e")
    cov = np.load(sys.argv[4])["total"]
    cov = 0.5*(cov + cov.T)
    i, j = np.triu_indices(base.size)
    np.savetxt(f"{FOLDER}/truth.cov", np.c_[i, j, cov[i, j]], fmt="%d %d %.17e")
    with open(f"{SOURCE}/dc1.dataset") as file:
        text = file.read()
    for old, new in (("challenge1.modelvector", "truth.modelvector"), ("cov_dc1", "truth.cov"),
                     ("= dc1.mask", f"= {SOURCE}/dc1.mask"), ("= challenge1.nz", f"= {SOURCE}/challenge1.nz")):
        text = text.replace(old, new)
    with open(f"{FOLDER}/truth.dataset", "w") as file:
        file.write(text)
    slopes = {name: derivative(f, point, name, step) for name, step in STEPS.items()}
    keep = np.loadtxt(f"{SOURCE}/dc1.mask")[:, 1] > 0.5
    spread = invert(fisher_matrix(slopes, cov, keep=keep)[0] + prior)
    np.savetxt(f"{FOLDER}/fisher.covmat", spread, header=" ".join(names))
    np.savez(f"{FOLDER}/first.npz", cov=cov, keep=keep, **slopes)


def second():
    worker, workers = int(sys.argv[4]), int(sys.argv[5])
    f = vector_function(FOLDER, "truth.dataset")
    error = np.sqrt(np.diag(np.loadtxt(f"{FOLDER}/fisher.covmat")))
    step = {name: SECOND_STEP*e for name, e in zip(names, error)}
    base, out = np.array(f(point)), {}
    for a, b in [(a, b) for i, a in enumerate(names) for b in names[i:]][worker::workers]:
        if a == b:
            out[f"{a}|{a}"] = second_derivatives(f, point, {a: step[a]}, center=base)[a, a]
            continue
        corner = {(s, t): np.array(f(dict(point, **{a: point[a] + s*step[a], b: point[b] + t*step[b]})))
                  for s in (-1, 1) for t in (-1, 1)}
        out[f"{a}|{b}"] = (corner[1, 1] - corner[1, -1] - corner[-1, 1] + corner[-1, -1])/(4*step[a]*step[b])
    np.savez(f"{FOLDER}/second_{worker}.npz", **out)


def chain():
    from cobaya.run import run
    seed = int(sys.argv[4])
    spread = np.loadtxt(f"{FOLDER}/fisher.covmat")
    error = dict(zip(names, np.sqrt(np.diag(spread))))
    start = np.random.default_rng(1000 + seed).multivariate_normal([point[name] for name in names], spread)
    params = {}
    for name, first in zip(names, start):
        if name in FLAT:
            shape = {"min": FLAT[name][0], "max": FLAT[name][1]}
        elif prior_width(name):
            shape = {"dist": "norm", "loc": point[name], "scale": prior_width(name)}
        else:
            shape = {"min": point[name] - 12*error[name], "max": point[name] + 12*error[name]}
        params[name] = {"prior": shape, "ref": float(first), "proposal": float(error[name])}
    for name in ("omegam", "omegab", "As_1e9"):
        params[name]["drop"] = True
    mnu = point.get("mnu", 0.06)
    params.update({
        "mnu": mnu, "tau": point.get("tau", 0.0697186), "w": -1.0, "wa": 0.0,
        "As": {"value": "lambda As_1e9: 1e-9*As_1e9"},
        "ombh2": {"value": "lambda omegab, H0: omegab*(H0/100)**2"},
        "omch2": {"value": "lambda omegam, omegab, H0: (omegam - omegab)*(H0/100)**2"
                           f" - ({mnu}*(3.046/3)**0.75)/94.0708"},
        "sigma8": {"derived": True}})
    run({"likelihood": {"dc1": {"class": "pycosmolike.cobaya.CosmolikeLikelihood", "kmax_boltzmann": 5.0,
                                "config": f"{FOLDER}/truth.dataset", "input_params": nuisance, **PAIRS}},
         "params": params,
         "theory": {"camb": {"extra_args": {
             "halofit_version": "takahashi", "AccuracyBoost": 1.1, "lens_potential_accuracy": 1.0,
             "num_massive_neutrinos": 1, "nnu": 3.046, "dark_energy_model": "ppf",
             "accurate_massive_neutrino_transfers": False}}},
         "sampler": {"mcmc": {"seed": seed, "covmat": f"{FOLDER}/fisher.covmat", "learn_proposal": False,
                              "oversample_power": 0.4, "Rminus1_stop": 1e-6, "Rminus1_cl_stop": 1e-6,
                              "max_samples": 10**9, "burn_in": 0, "output_every": "120s", "measure_speeds": True}},
         "output": f"{FOLDER}/chain_{seed}", "resume": True})


def read_chains():
    """The chains without their first quarter: weights, offsets from the truth, and chi^2, priors included."""
    chains = []
    for path in sorted(glob.glob(f"{FOLDER}/chain_*.1.txt")):
        with open(path) as file:
            head, *lines = file.readlines()
        head = head.split()[1:]
        rows = np.array([line.split() for line in lines if len(line.split()) == len(head)], dtype=float)
        rows = rows[len(rows)//4:]
        x = rows[:, [head.index(name) for name in names]] - [point[name] for name in names]
        chains.append((rows[:, 0], x, rows[:, head.index("chi2__dc1")] + np.sum(x @ prior*x, axis=1)))
    return chains


def second_order_terms():
    """The covariance, the entries kept, and the first and second derivatives."""
    stored = np.load(f"{FOLDER}/first.npz")
    curves = {}
    for path in glob.glob(f"{FOLDER}/second_*.npz"):
        with np.load(path) as part:
            curves.update({tuple(pair.split("|")): part[pair] for pair in part.files})
    return stored["cov"], stored["keep"], {name: stored[name] for name in names}, curves


def weigh():
    worker, workers, number = (int(v) for v in sys.argv[4:7])
    cov, keep, slopes, curves = second_order_terms()
    got = dali_samples(slopes, curves, cov, keep=keep, priors=prior, steps=5000, seed=1 + worker)
    chosen = np.random.default_rng(1).choice(len(got["samples"]), number//workers, replace=False)
    x, near, true = got["samples"][chosen], got["chi2"][chosen], np.full(len(chosen), np.inf)
    f = vector_function(FOLDER, "truth.dataset")
    base, lower = np.array(f(point))[keep], np.linalg.cholesky(cov[np.ix_(keep, keep)])
    for k, offset in enumerate(x):
        at = {**point, **{name: point[name] + value for name, value in zip(names, offset)}}
        if all(low < at[name] < high for name, (low, high) in FLAT.items()):
            change = np.linalg.solve(lower, np.array(f(at))[keep] - base)
            true[k] = change @ change + offset @ prior @ offset
        if k % 20 == 19 or k == len(x) - 1:
            np.savez(f"{FOLDER}/weighed_{worker}.npz", x=x[:k + 1], near=near[:k + 1], true=true[:k + 1])


def weighed(error):
    """The reweighted samples' errors over the Fisher matrix's, and their means in units of its errors."""
    parts = [np.load(path) for path in sorted(glob.glob(f"{FOLDER}/weighed_*.npz"))]
    if not parts:
        return None
    x, near, true = (np.concatenate([part[key] for part in parts]) for key in ("x", "near", "true"))
    weight = np.exp(0.5*(near - true) - 0.5*np.max(near - true))
    size = weight.sum()**2/np.sum(weight**2)
    print(f"{len(x)} samples of second order reweighted by the true chi^2: they count as {size:.0f}; the largest "
          f"weight is {weight.max()/weight.sum():.4f} of the sum")
    mean = np.average(x, axis=0, weights=weight)
    return np.sqrt(np.average((x - mean)**2, axis=0, weights=weight))/error, mean/error, size


def compare():
    cov, keep, slopes, curves = second_order_terms()
    error = np.sqrt(np.diag(np.loadtxt(f"{FOLDER}/fisher.covmat")))
    chains = read_chains()
    weights = np.concatenate([w for w, _, _ in chains])
    x, true = (np.concatenate([c[i] for c in chains]) for i in (1, 2))
    pick = slice(None, None, max(1, len(x)//20000))
    for label, pairs in (("the Fisher matrix", {}), ("second order", curves)):
        off = dali_chi2(x[pick], slopes, pairs, cov, keep=keep, priors=prior) - true[pick]
        print(f"chi^2 of {label} against the chains' own: median {np.median(off):+.2f}, rms "
              f"{np.sqrt(np.mean(off**2)):.2f} (their mean chi^2 {np.average(true, weights=weights):.1f})")
    got = dali_samples(slopes, curves, cov, keep=keep, priors=prior, steps=20000)
    print(f"second order: acceptance {got['acceptance']:.2f}, halves apart by {got['halves'][0]:.3f} and "
          f"{got['halves'][1]:.3f} of an error; {len(chains)} chains\n")
    exact = weighed(error)
    print("| Parameter | Fisher error | Sampled / Fisher | Reweighted / Fisher | Second order / Fisher | Sampled "
          "mean's offset (error) | Reweighted mean's offset | R - 1 |\n|---|---|---|---|---|---|---|---|")
    for i, name in enumerate(names):
        mean = np.array([np.average(c[:, i], weights=w) for w, c, _ in chains])
        within = np.mean([np.cov(c[:, i], aweights=w) for w, c, _ in chains])
        spread = np.sqrt(np.cov(x[:, i], aweights=weights))
        print(f"| {name} | {error[i]:.4g} | {spread/error[i]:.3f} | "
              f"{'' if exact is None else format(exact[0][i], '.3f')} | {got['samples'][:, i].std()/error[i]:.3f} | "
              f"{mean.mean()/error[i]:+.2f} ± {mean.std(ddof=1)/np.sqrt(len(mean))/error[i]:.2f} | "
              f"{'' if exact is None else format(exact[1][i], '+.2f')} | "
              f"{np.var(mean, ddof=1)/within:.3f} |")
    np.savez(f"{FOLDER}/samples.npz", names=names, samples=got["samples"][::5])


{"setup": setup, "second": second, "chain": chain, "weigh": weigh, "compare": compare}[COMMAND]()
finish()
