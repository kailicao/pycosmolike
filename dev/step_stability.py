"""The five-point derivatives' stability over steps from 1e-8 to 0.05, in the photo-z shifts and the linear biases, at
DC1's maximum-likelihood point (the alignments at zero), with the dual numbers as the exact reference where they reach.

1. The Limber spectra (what `pycosmolike/autodiff.py` restates): the package's C_ss of every source pair, C_gs of the
   pairs the model includes, and C_gg of every lens bin (RSD off), at l = 30, 100, 300, 1000, and 3000; each
   parameter's five-point derivative at each step against the dual numbers' (DZ_S<i>: the lens and source shifts
   together, as the challenge ties them, the sum of the two tangents). The error, per spectrum, is the largest
   difference over l in units of the largest dual derivative of that spectrum in that parameter; reported are the
   worst spectrum, the largest difference in units of the largest dual derivative of all, and each step's change
   from the next smaller one (per spectrum). The restatement's own values differ from the package's by up to 0.2%
   (0.5% for the lens spectra), the floor of the first two.
2. The real-space data vector (DC1's configuration: non-Limber, RSD; beyond the dual numbers): each parameter's
   five-point derivative at each step against that at the next smaller one, in units of DC1's error bars per
   `ref_scale` of the parameter (the Fisher paper's plan), on DC1's mask; and the steps the paper's plan takes.

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA:
    python dev/step_stability.py <out.json> [--part=1|2] [--limber] [--names=roman_B1_2,...]
(--limber: part 2 with the Limber projection everywhere, to tell the non-Limber C_l's adaptive freezing of bins,
cosmo2D.c's `C_cl_tomo`, from other causes of a jump.)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, "..", "tests")
ELL = np.array([30.0, 100.0, 300.0, 1000.0, 3000.0])
STEPS = np.geomspace(1e-8, 5e-2, 21)  # Down past the Fisher plan's smallest photo-z step, 0.003/2^18.
NAMES = [f"roman_DZ_S{i + 1}" for i in range(8)] + [f"roman_B1_{i + 1}" for i in range(8)]


def five_point(f, point, name, h):
    values = [f(dict(point, **{name: point[name] + s*h})) for s in (-2, -1, 1, 2)]
    return (values[0] - 8*values[1] + 8*values[2] - values[3])/(12*h)


def part1(params, tables, data):
    from pycosmolike._translated.cosmolike import cosmo2D
    from pycosmolike.autodiff import limber_3x2pt, nz_spline
    from pycosmolike.config import Config
    from pycosmolike.model import Model
    model = Model.from_config(Config.from_dataset(os.path.join(data, "dc1_real"), "dc1.dataset",
                                                  tracers={"include_RSD_GG": 0}))
    nl = ns = 8
    ss = [(i, j) for i in range(ns) for j in range(i, ns)]
    model.update(params, tables)
    gs = [(i, j) for i in range(nl) for j in range(ns)
          if all(cosmo2D.C_gs_tomo_limber(float(ell), i, j) != 0 for ell in ELL)]

    def spectra(point):
        model.update(point, tables)
        return np.concatenate([np.array([[cosmo2D.C_ss_tomo_limber(float(ell), i, j, 1) for ell in ELL]
                                         for i, j in ss]),
                               np.array([[cosmo2D.C_gs_tomo_limber(float(ell), i, j) for ell in ELL] for i, j in gs]),
                               np.array([[cosmo2D.C_gg_tomo_limber(float(ell), i, i) for ell in ELL]
                                         for i in range(nl)])])

    nz = nz_spline(os.path.join(data, "dc1_real", "challenge1.nz"))
    dz = np.array([params[f"roman_DZ_S{i + 1}"] for i in range(8)])
    bias = np.array([params[f"roman_B1_{i + 1}"] for i in range(8)])
    full = limber_3x2pt(ELL, tables, nz, dz, nz, dz, bias)

    def dual(name):
        q = int(name[-1]) - 1
        rows = []
        if name.startswith("roman_DZ_S"):
            t_ss, t_gs, t_gg = (full["ss"].tangent[q] + full["ss"].tangent[8 + q],
                                full["gs"].tangent[q] + full["gs"].tangent[8 + q],
                                full["gg"].tangent[q] + full["gg"].tangent[8 + q])
        else:
            t_ss, t_gs, t_gg = (full["ss"].tangent[16 + q], full["gs"].tangent[16 + q], full["gg"].tangent[16 + q])
        rows += [t_ss[i, j] for i, j in ss] + [t_gs[i, j] for i, j in gs] + [t_gg[i, i] for i in range(nl)]
        return np.array(rows)

    out = {"ell": ELL.tolist(), "steps": STEPS.tolist(), "pairs": {"ss": len(ss), "gs": len(gs), "gg": nl},
           "params": {}}
    for name in NAMES:
        tick = time.perf_counter()
        ref = dual(name)
        scale = np.abs(ref).max(axis=1)
        held = scale > 1e-12*np.abs(ref).max()  # The spectra that depend on the parameter.
        errors, overall, change, previous = [], [], [], None
        for h in STEPS:
            d = five_point(spectra, params, name, h)
            errors.append(float(np.max(np.abs(d[held] - ref[held]).max(axis=1)/scale[held])))
            overall.append(float(np.abs(d[held] - ref[held]).max()/scale.max()))
            if previous is not None:
                change.append(float(np.max(np.abs(d[held] - previous[held]).max(axis=1)/scale[held])))
            previous = d
        best = int(np.argmin(errors))
        out["params"][name] = {"errors": errors, "errors_of_the_largest": overall,
                               "change_from_the_smaller_step": change, "best_step": float(STEPS[best]),
                               "best_error": errors[best], "spectra": int(held.sum()),
                               "seconds": time.perf_counter() - tick}
        print(f"part 1, {name}: against the dual numbers, per spectrum (of the largest of all): "
              + ", ".join(f"{h:.1e}: {e:.1e} ({o:.1e})" for h, e, o in zip(STEPS, errors, overall))
              + "; the change from the smaller step, per spectrum: "
              + ", ".join(f"{h:.1e}: {c:.1e}" for h, c in zip(STEPS[1:], change)), flush=True)
    return out


def part2(params, tables, data, limber=False, names=None):
    from pycosmolike import Likelihood
    from pycosmolike.config import Config
    from pycosmolike.model import Model
    cfg = Config.from_dataset(os.path.join(data, "dc1_real"), "dc1.dataset",
                              **({"twopoint": {"adopt_limber_gs": 1, "adopt_limber_gg": 1}} if limber else {}))
    model = Model.from_config(cfg)
    like = Likelihood.from_config(cfg, model.layout)
    keep = np.flatnonzero(np.asarray(like.mask) > 0)
    sigma = np.sqrt(np.diag(np.asarray(like.cov)))[keep]
    plan = json.load(open(os.path.join(TESTS, "params", "fisher_dc1_real.json")))

    def vector(point):
        model.update(point, tables)
        return np.asarray(model.compute_data_vector())[keep]

    out = {"steps": STEPS.tolist(), "limber": limber, "params": {}}
    for name in names or NAMES:
        unit = plan["ref_scale"][name]
        ds = [five_point(vector, params, name, h) for h in STEPS]
        change = [float(np.max(np.abs(ds[k] - ds[k - 1])*unit/sigma)) for k in range(1, len(STEPS))]
        step = plan["steps"][name]
        plan_step = unit/2.0**int(step) if step != "fit17" else None
        out["params"][name] = {"change_from_the_smaller_step": change, "ref_scale": unit, "plan_step": plan_step}
        print(f"part 2, {name}: " + ", ".join(f"{h:.1e}: {c:.1e}" for h, c in zip(STEPS[1:], change))
              + f" (the plan's step {plan_step})", flush=True)
    return out


if __name__ == "__main__":
    from pycosmolike.cosmology.camb_run import likelihood_tables
    data = os.environ["PYCOSMOLIKE_DATA"]
    params = json.load(open(os.path.join(TESTS, "params", "dc1_real_ml.json")))
    params.update(roman_A1_1=0.0, roman_A1_2=0.0)
    tables = likelihood_tables(params, kmax=5.0)
    parts = [a.split("=")[1] for a in sys.argv if a.startswith("--part=")] or ["1", "2"]
    result = {}
    if "1" in parts:
        result["part1"] = part1(params, tables, data)
    if "2" in parts:
        names = [a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--names=")]
        result["part2"] = part2(params, tables, data, "--limber" in sys.argv, names[0] if names else None)
    json.dump(result, open(sys.argv[1], "w"), indent=1)
