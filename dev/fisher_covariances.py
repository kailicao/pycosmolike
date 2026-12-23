"""DC1's Fisher forecast under different covariances, and with the covariance's own derivatives (the trace term).

The data vector's derivatives are taken at the Fisher paper's MAP point by its plan (tests/params/fisher_dc1_real.json),
with the biases' steps of `pycosmolike.fisher.forecast_steps` (from 1e-4 to 5e-3, where they are stable). Each
covariance given (an archive's total, or the challenge's file) gives the 3x2pt figures of merit with every parameter
free and with the paper's priors on the photo-z shifts and shear calibrations, on DC1's mask; with `--trace`, the
trace term (1/2) tr(C^-1 d_i C C^-1 d_j C) is added, from the covariance's derivatives that `covderiv` computes: the
covariance of the data vector's model (`covariance_from_model`, massless neutrinos, as its forecast requires) moved
by `covariance_at` along a five-point stencil in one parameter, at the data vector's step for the nuisance parameters
and for H0, Omega_b, and Omega_m, and at a quarter of the challenge's `ref.scale` for A_s and n_s (whose data-vector
derivatives fit 17 points across the whole `ref.scale`); `regression` for the cosmological parameters, as for the
data vector.

Usage (the inputs' folder in PYCOSMOLIKE_DATA; one thread per process):
    python fisher_covariances.py derivs <out.npz>
    python fisher_covariances.py covderiv <parameter> <out folder> [--full]     # one process per parameter
    python fisher_covariances.py fom <derivs.npz> <out.md> <label>=<cov.npz or the challenge's file> ...
                                     [--trace <covderiv folder>]
    python fisher_covariances.py --list                                            # the parameters
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(os.path.dirname(HERE), "tests")
COSMOLOGY = ("As_1e9", "ns", "H0", "omegab", "omegam")  # The Fisher paper's cosmological parameters.

from pycosmolike.fisher import (derivative, figures_of_merit, fisher_matrix, forecast_steps, planned_derivatives,  # noqa: E402
                                read_covariance, to_sigma8)


def inputs():
    return json.load(open(os.path.join(TESTS, "params", "fisher_dc1_real.json")))


ALL = list(inputs()["steps"])  # The 31 parameters, in the paper's order.


def derivatives(inp, data):
    """The data vector at the paper's point and its planned derivatives (as tests/fisher_table1.py takes them)."""
    from pycosmolike.config import Config
    from pycosmolike.cosmology.camb_run import likelihood_tables
    from pycosmolike.fisher import DataVectorFunction
    from pycosmolike.model import Model
    f = DataVectorFunction(Model.from_config(Config.roman_real(os.path.join(data, "dc1_real"))),
                           lambda p: likelihood_tables(p, kmax=5.0))
    base = f(inp["point"])
    out = planned_derivatives(f, inp["point"], inp["ref_scale"], forecast_steps(inp), regression=COSMOLOGY,
                              center=base)
    return base, out, bool(np.array_equal(f(inp["point"]), base))


def covderiv(name, out, full):
    from pycosmolike.config import Config
    from pycosmolike.cosmology.camb_run import likelihood_tables
    from pycosmolike.fisher import CovarianceFunction
    from pycosmolike.forecast import covariance_from_model
    from pycosmolike.model import Model
    inp = inputs()
    point = dict(inp["point"], mnu=0.0)
    tables = lambda p: likelihood_tables(p, kmax=5.0)  # noqa: E731
    model = Model.from_config(Config.roman_real(os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real")))
    model.update(point, tables(point))
    cov = covariance_from_model(model, low=not full)
    f = CovarianceFunction(cov, tables)
    scale, step = inp["ref_scale"][name], forecast_steps(inp)[name]
    t0 = time.time()
    c0 = f(point)
    if step == "fit17":
        d = derivative(f, point, name, scale/4, scheme="regression", center=c0)
    elif name in COSMOLOGY:
        d = derivative(f, point, name, scale/2.0**int(step), scheme="regression", center=c0)
    else:
        d = derivative(f, point, name, scale/2.0**int(step), scheme="five-point")
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, f"{name}.npy"), d)
    rel = np.max(np.abs(np.diag(d))/np.diag(c0))
    print(f"{name}: {time.time() - t0:.0f} s; largest |dC/dp| / C_ii {rel:.3g}", flush=True)


def read(path):
    if path.endswith(".npz"):
        return np.load(path)["total"]
    return read_covariance(path)["total"]


def fom(derivs_file, md, specs, trace):
    inp = inputs()
    z = np.load(derivs_file)
    D = to_sigma8({p: z[p] for p in ALL}, inp["dsigma8"])
    names = list(D)
    keep = np.loadtxt(os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real", "dc1.mask"))[:, 1] != 0
    priors = np.diag([1.0/inp["prior_scale"][p]**2 if p.startswith(("roman_DZ_S", "roman_M")) else 0.0
                      for p in names])
    dC = None
    if trace:
        files = {p: os.path.join(trace, f"{p}.npy") for p in ALL}
        raw = {p: np.load(f) for p, f in files.items() if os.path.exists(f)}
        dC = to_sigma8(raw, inp["dsigma8"]) if "As_1e9" in raw else raw
    lines = ["| Covariance | Trace term | FoM1 | FoM2 | FoM1, priors | FoM2, priors | sigma(sigma8) | sigma(Omega_m) |",
             "|---|---|---|---|---|---|---|---|"]
    for spec in specs:
        label, path = spec.split("=", 1)
        C = read(path)
        for with_trace in ([False, True] if dC else [False]):
            F, _ = fisher_matrix(D, C, names, keep, dC if with_trace else None)
            a, b = figures_of_merit(F, names), figures_of_merit(F, names, priors)
            lines.append(f"| {label} | {'yes (' + str(len(dC)) + ' parameters)' if with_trace else 'no'} | "
                         f"{a['FoM1']:.1f} | {a['FoM2']:.1f} | {b['FoM1']:.1f} | {b['FoM2']:.1f} | "
                         f"{a['errors']['sigma8']:.4g} | {a['errors']['omegam']:.4g} |")
    open(md, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "--list":
        print("\n".join(ALL))
    elif sys.argv[1] == "derivs":
        base, d, same = derivatives(inputs(), os.environ["PYCOSMOLIKE_DATA"])
        np.savez(sys.argv[2], base=base, **d)
        print(f"saved; the point again identical: {same}")
    elif sys.argv[1] == "covderiv":
        covderiv(sys.argv[2], sys.argv[3], "--full" in sys.argv)
    elif sys.argv[1] == "fom":
        args = sys.argv[4:]
        trace = None
        if "--trace" in args:
            i = args.index("--trace")
            trace = args[i + 1]
            args = args[:i] + args[i + 2:]
        fom(sys.argv[2], sys.argv[3], args, trace)
    os._exit(0)
