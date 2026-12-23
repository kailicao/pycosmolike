"""The super-sample part's choices (`tidal` and `long_mode`) and what they do to DC1's parameter errors: the table of
docs/checks/covariance.md (Dec 22, 2026), at the challenge's assumed truth and full accuracy.

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA:
    python dev/super_sample_forms.py run <space> <form> <folder>      one covariance: base, tidal, flat_sky, full_sky
    python dev/super_sample_forms.py derivs <space> <out.npz>         the data vector's derivatives, 31 parameters
    python dev/super_sample_forms.py compare <space> <folder> <derivs.npz> <mask file>
A covariance takes about 12 core-minutes, the derivatives a few minutes. The priors are the challenge's: 0.003 (real
space) or 0.002 (Fourier) on each photo-z shift of the sources, and 0.005 on each shear calibration.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
PARAMS = os.path.join(HERE, "..", "tests", "params")
FORMS = {"base": {}, "tidal": {"tidal": "tree_level"}, "flat_sky": {"long_mode": "flat_sky"},
         "full_sky": {"long_mode": "full_sky"}}
COSMOLOGY = ("As_1e9", "ns", "H0", "omegab", "omegam")
SHIFT_PRIOR = {"real": 0.003, "fourier": 0.002}
CALIBRATION_PRIOR = 0.005
BLOCKS = {"real": {"xi+": (0, 540), "xi-": (540, 1080), "gammat": (1080, 1995), "w": (1995, 2115)},
          "fourier": {"EE": (0, 540), "gs": (540, 1470), "gg": (1470, 1590)}}
SHEAR = {"real": 1080, "fourier": 540}  # The cosmic-shear entries come first.


def setup(space: str) -> tuple:
    """The point, the model, and the provider's tables as a function of the point."""
    from pycosmolike import Config, Model
    from pycosmolike.cosmology.camb_run import likelihood_tables
    with open(os.path.join(PARAMS, f"dc1_{space}_assumed_truth.json")) as f:
        point = json.load(f)
    data = os.environ["PYCOSMOLIKE_DATA"]
    if space == "real":
        config = Config.roman_real(os.path.join(data, "dc1_real"))
    else:
        config = Config.from_dataset(os.path.join(data, "fourier", "dc1_fourier"), "dc1.dataset",
                                     layout={"ggl_exclude": [[7, 0], [7, 1]]})
    return point, Model.from_config(config), lambda p: likelihood_tables(p, kmax=5.0 if space == "real" else 20.0,
                                                                         space=space)


def run(space: str, form: str, folder: str) -> None:
    from pycosmolike.forecast import covariance_from_model
    point, model, tables = setup(space)
    given = tables(point)
    model.update(point, given)
    result = covariance_from_model(model, point, given, choices=dict(FORMS[form], neutrinos="cb")).compute()
    np.savez(os.path.join(folder, f"{space}_{form}.npz"),
             **{part: result[part] for part in ("gaussian", "ssc", "cng", "total", "rows")})


def derivs(space: str, out: str) -> None:
    from pycosmolike.fisher import DataVectorFunction, forecast_steps, planned_derivatives
    point, model, tables = setup(space)
    with open(os.path.join(PARAMS, "fisher_dc1_real.json")) as f:
        plan = json.load(f)
    vector = DataVectorFunction(model, tables)
    base = vector(point)
    sigma8 = planned_derivatives(lambda p: np.array([vector.tables_at(p)["sigma8"]]), point, plan["ref_scale"],
                                 {name: "fit17" for name in COSMOLOGY})
    slopes = planned_derivatives(vector, point, plan["ref_scale"], forecast_steps(plan), regression=COSMOLOGY,
                                 center=base)
    np.savez(out, base=base, dsigma8=json.dumps({name: float(sigma8[name][0]) for name in COSMOLOGY}), **slopes)


def errors(slopes: dict, sigma8: dict, total: np.array, keep: np.array, space: str) -> dict:
    """The marginalized errors with the priors, sigma8's from its own derivatives."""
    from pycosmolike.fisher import fisher_matrix, invert
    matrix, names = fisher_matrix(slopes, total, keep=keep)
    width = [SHIFT_PRIOR[space] if "_DZ_S" in n else CALIBRATION_PRIOR if n.startswith("roman_M") else np.inf
             for n in names]
    covariance = invert(matrix + np.diag(1/np.square(width)))
    direction = np.array([sigma8.get(name, 0.0) for name in names])
    return {**dict(zip(names, np.sqrt(np.diag(covariance)))), "sigma8": np.sqrt(direction @ covariance @ direction)}


def compare(space: str, folder: str, derivatives: str, mask_file: str) -> None:
    with np.load(derivatives) as z:
        sigma8 = json.loads(str(z["dsigma8"]))
        slopes = {name: z[name] for name in z.files if name not in ("base", "dsigma8")}
    keep = np.loadtxt(mask_file)[:, 1] > 0.5
    shear = keep & (np.arange(keep.size) < SHEAR[space])
    covs = {}
    for form in FORMS:
        with np.load(os.path.join(folder, f"{space}_{form}.npz")) as z:
            covs[form] = {part: z[part] for part in ("ssc", "total")}
    no_biases = {name: slope for name, slope in slopes.items() if "_B1_" not in name}
    base = {probes: errors(given, sigma8, covs["base"]["total"], rows, space)
            for probes, given, rows in (("3x2pt", slopes, keep), ("shear", no_biases, shear))}
    print("| Space | Choice | Super-sample diagonal: " + ", ".join(BLOCKS[space])
          + " | omegam, 3x2pt | sigma8, 3x2pt | omegam, shear | sigma8, shear |\n|---|---|---|---|---|---|---|")
    for form in list(FORMS)[1:]:
        ratio = np.diag(covs[form]["ssc"])/np.diag(covs["base"]["ssc"])
        medians = [f"{np.median(ratio[a:b][keep[a:b]]):.2f}" for a, b in BLOCKS[space].values()]
        moved = {"3x2pt": errors(slopes, sigma8, covs[form]["total"], keep, space),
                 "shear": errors(no_biases, sigma8, covs[form]["total"], shear, space)}
        cells = [f"{moved[probes][name]/base[probes][name]:.3f}" for probes in base for name in ("omegam", "sigma8")]
        print(f"| {space} | {form} | {', '.join(medians)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    steps = {"run": run, "derivs": derivs, "compare": compare}
    if len(sys.argv) < 4 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    steps[sys.argv[1]](*sys.argv[2:])
    sys.stdout.flush()
    os._exit(0)
