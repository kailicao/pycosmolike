"""What CMB lensing adds to DC1's Fourier-space constraints: the marginalized errors of the 3x2pt vector alone, with
the cross-spectra, and with the auto-spectrum too, at DC1's assumed truth (`pycosmolike.covariance.cmb`, a prototype).

The parameters, their steps, and the priors are DC1's forecast's (31 parameters); the CMB's bands are the 3x2pt
vector's within the multipoles given. The reconstruction noise is an input: white levels, or a table of L and N_L
(the convergence's; no information beyond the table's multipoles). A white level stands for no experiment.

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA:
    python dev/cmb_gain.py derivs <out.npz>
    python dev/cmb_gain.py errors <derivs.npz> <out.json> [--low] [--lmax 2000] [--area <deg2 of the auto-spectrum>]
                                  <noise level or table> ...
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
PARAMS = os.path.join(HERE, "..", "tests", "params")
COSMOLOGY = ("As_1e9", "ns", "H0", "omegab", "omegam")
NO_INFORMATION = 1.0  # A noise power some 1e7 times the convergence's own.
SHIFT_PRIOR, CALIBRATION_PRIOR = 0.002, 0.005  # The challenge's: the sources' photo-z shifts, the shear calibration.
KEPT = ("omegam", "sigma8", "ns", "H0", "roman_A1_1", "roman_M1", "roman_B1_1", "roman_DZ_S1")


def setup() -> tuple:
    """The point, the model, and the provider's tables as a function of the point."""
    from pycosmolike import Config, Model
    from pycosmolike.cosmology.camb_run import likelihood_tables
    with open(os.path.join(PARAMS, "dc1_fourier_assumed_truth.json")) as f:
        point = json.load(f)
    config = Config.from_dataset(os.path.join(os.environ["PYCOSMOLIKE_DATA"], "fourier", "dc1_fourier"),
                                 "dc1.dataset", layout={"ggl_exclude": [[7, 0], [7, 1]]})
    return point, Model.from_config(config), lambda p: likelihood_tables(p, kmax=20.0, space="fourier")


def errors(slopes: dict, sigma8: dict, total: np.array, keep: np.array) -> dict:
    """The marginalized errors with the priors, sigma8's from its own derivatives."""
    from pycosmolike.fisher import fisher_matrix, invert
    matrix, names = fisher_matrix(slopes, total, keep=keep)
    width = [SHIFT_PRIOR if "_DZ_S" in n else CALIBRATION_PRIOR if n.startswith("roman_M") else np.inf for n in names]
    covariance = invert(matrix + np.diag(1/np.square(width)))
    direction = np.array([sigma8.get(name, 0.0) for name in names])
    return {**dict(zip(names, np.sqrt(np.diag(covariance)))), "sigma8": np.sqrt(direction @ covariance @ direction)}


def derivs(out: str) -> None:
    from pycosmolike.cmb_lensing import cmb_lensing_vector
    from pycosmolike.fisher import DataVectorFunction, forecast_steps, planned_derivatives
    point, model, tables = setup()
    with open(os.path.join(PARAMS, "fisher_dc1_real.json")) as f:
        plan = json.load(f)
    inner = DataVectorFunction(model, tables)
    first, last = model.layout.band_limits()
    centers = model.layout.ell if model.layout.fourier_bands == "centers" else None  # The challenge's vector's.

    def vector(params):
        return np.concatenate((inner(params), cmb_lensing_vector(model, first, last, centers=centers)))

    base = vector(point)
    sigma8 = planned_derivatives(lambda p: np.array([inner.tables_at(p)["sigma8"]]), point, plan["ref_scale"],
                                 {name: "fit17" for name in COSMOLOGY})
    slopes = planned_derivatives(vector, point, plan["ref_scale"], forecast_steps(plan), regression=COSMOLOGY,
                                 center=base)
    np.savez(out, base=base, dsigma8=json.dumps({name: float(sigma8[name][0]) for name in COSMOLOGY}), **slopes)


def noise_of(text: str):
    if not os.path.exists(text):
        return float(text)
    ell, values = np.loadtxt(text, usecols=(0, 1)).T
    return lambda modes: np.interp(modes, ell, values, left=NO_INFORMATION, right=NO_INFORMATION)


def gains(options) -> None:
    from pycosmolike.covariance.cmb import joint_covariance
    from pycosmolike.forecast import covariance_from_model
    with np.load(options.derivs) as z:
        sigma8 = json.loads(str(z["dsigma8"]))
        slopes = {name: z[name] for name in z.files if name not in ("base", "dsigma8")}
        base = z["base"]
    point, model, tables = setup()
    given = tables(point)
    model.update(point, given)
    cov = covariance_from_model(model, point, given, low=options.low, choices={"neutrinos": "cb"})
    cov.compute()
    first, last = model.layout.band_limits()
    nband, nlens = len(first), cov.result["nlens"]
    size = cov.result["total"].shape[0]
    mask = np.loadtxt(os.path.join(os.environ["PYCOSMOLIKE_DATA"], "fourier", "dc1_fourier", "dc1.mask"))[:, 1] > 0.5
    extra = np.tile(last <= options.lmax, (base.size - size)//nband)
    auto = np.arange(extra.size) >= extra.size - nband
    keeps = {"3x2pt": (mask, 0*extra), "with the cross-spectra": (mask, extra & ~auto),
             "with the auto-spectrum too": (mask, extra)}
    out = {}
    for text in options.noise:
        joint = joint_covariance(cov, noise_of(text), first, last, auto_area_deg2=options.area)
        found = {}
        for label, parts in keeps.items():
            keep = np.concatenate(parts).astype(bool)
            found[label] = {name: float(v) for name, v in errors(slopes, sigma8, joint["total"], keep).items()}
        offset = np.max(np.abs(joint["vector"] - base[size:])/np.sqrt(np.diag(joint["total"])[size:]))
        inverse = np.linalg.inv(joint["total"][size:, size:][np.ix_(extra, extra)])
        out[text] = {"errors": found, "vector_offset_sigma": float(offset),
                     "signal_to_noise": float(np.sqrt(base[size:][extra] @ inverse @ base[size:][extra]))}
        print(f"N_L = {text}: signal-to-noise of CMB lensing's bands {out[text]['signal_to_noise']:.0f}; the two "
              f"vectors within {offset:.3f} sigma")
        print("| Errors over the 3x2pt's | " + " | ".join(KEPT) + " |\n|---" + "|---"*len(KEPT) + "|")
        for label in list(keeps)[1:]:
            print(f"| {label} | " + " | ".join(f"{found[label][n]/found['3x2pt'][n]:.3f}" for n in KEPT) + " |")
    with open(options.out, "w") as f:
        json.dump({"nlens": int(nlens), "lmax": options.lmax, "low": options.low, "noise": out}, f, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest="step", required=True)
    one = steps.add_parser("derivs")
    one.add_argument("out")
    two = steps.add_parser("errors")
    two.add_argument("derivs")
    two.add_argument("out")
    two.add_argument("noise", nargs="+")
    two.add_argument("--low", action="store_true")
    two.add_argument("--lmax", type=int, default=2000)
    two.add_argument("--area", type=float, default=None)
    chosen = parser.parse_args()
    if chosen.step == "derivs":
        derivs(chosen.out)
    else:
        gains(chosen)
    sys.stdout.flush()
    os._exit(0)
