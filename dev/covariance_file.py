"""The challenge's covariance files, made by CosmoCov, against the package's covariance, one setting at a time: from the
data vector's own model to the inputs and the choices that reproduce the files (docs/checks/covariance.md).

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA:
    python dev/covariance_file.py <space> <derivs.npz> [low] [steps, such as 0,1,2]
where the derivatives are those of `dev/super_sample_forms.py derivs`. Each step keeps the ones before it. A line gives,
over the mask's entries, the medians of the file's variances over the package's by block, the Gaussian and the
non-Gaussian columns apart, and how far a fit with the package's covariance lies from one with the file's, the data's
scatter being the file's, in units of the error (`pycosmolike.fisher.fit_scatter`, with the challenge's priors on the
photo-z shifts and the calibration). A step takes about 12 core-minutes, at low accuracy 1.

The files' inputs are inferred: the challenge's READMEs give the area and the densities, and the others are those at
which the Gaussian column follows, block by block and bin by bin.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
PARAMS = os.path.join(HERE, "..", "tests", "params")
# The cosmology of both files: Planck 2015's, sigma8 0.831 (A_s from it).
COSMOLOGY = {"omegam": 0.3156, "omegab": 0.0491685, "H0": 67.27, "ns": 0.9645, "As_1e9": 2.1274944911, "mnu": 0.0,
             "w": -1.0, "wa": 0.0}
FIRST_BIAS = {"real": 1.3, "fourier": 1.4}  # The first lens bin's; each next one 0.1 more.
SHAPE_NOISE = {"real": 0.26, "fourier": 0.39441348451/np.sqrt(2.0)}  # Per component; Fourier: CosmoCov's DES example.
FOLDER = {"real": "dc1_real", "fourier": os.path.join("fourier", "dc1_fourier")}
BLOCKS = {"real": {"xi+": (0, 540), "xi-": (540, 1080), "gammat": (1080, 1995), "w": (1995, 2115)},
          "fourier": {"EE": (0, 540), "gs": (540, 1470), "gg": (1470, 1590)}}
SHIFT_PRIOR = {"real": 0.003, "fourier": 0.002}
CALIBRATION_PRIOR = 0.005
PLAIN = {"ia": {"ia": "none"}, "nonlimber": False, "rsd": False, "shear_calibration": False,
         "fourier_bands": "averages"}
STEPS = (("the data vector's model and point", {}), ("no alignments, Limber, no RSD, band averages", PLAIN),
         ("the file's cosmology", "cosmology"), ("the file's biases", "bias"), ("the file's shape noise", "noise"),
         ("no connected part", {"connected": "none"}),
         ("the tree-level response, today's slope", {"response": "tree_level_today"}),
         ("the counts' mean shell by shell", {"survey_mean": "local"}),
         ("a disk on the flat sky", {"long_mode": "flat_sky"}))


def main(space: str, derivatives: str, low: bool, wanted: list) -> None:
    from pycosmolike import Config, Model
    from pycosmolike.cosmology.camb_run import likelihood_tables
    from pycosmolike.fisher import fit_scatter, read_covariance
    from pycosmolike.forecast import DC1_SURVEY, covariance_from_model
    folder = os.path.join(os.environ["PYCOSMOLIKE_DATA"], FOLDER[space])
    layout = {} if space == "real" else {"layout": {"ggl_exclude": [[7, 0], [7, 1]]}}
    model = Model.from_config(Config.from_dataset(folder, "dc1.dataset", **layout))
    with open(os.path.join(PARAMS, f"dc1_{space}_assumed_truth.json")) as f:
        point = json.load(f)
    with np.load(derivatives) as z:
        sigma8 = json.loads(str(z["dsigma8"]))
        slopes = {name: z[name] for name in z.files if name not in ("base", "dsigma8")}
    width = [SHIFT_PRIOR[space] if "_DZ_S" in n else CALIBRATION_PRIOR if n.startswith("roman_M") else np.inf
             for n in slopes]
    priors = np.diag(1/np.square(width))
    direction = np.array([sigma8.get(name, 0.0) for name in slopes])
    keep = np.loadtxt(os.path.join(folder, "dc1.mask"))[:, 1] > 0.5
    there = read_covariance(os.path.join(folder, "cov_dc1"), n=keep.size)
    choices, survey, tables = {"neutrinos": "cb"}, dict(DC1_SURVEY), None
    for number, (name, change) in enumerate(STEPS):
        if change == "cosmology":
            point.update(COSMOLOGY)
            tables = None
        elif change == "bias":
            point.update({f"roman_B1_{i + 1}": FIRST_BIAS[space] + 0.1*i for i in range(8)})
        elif change == "noise":
            survey["sigma_e_component"] = [SHAPE_NOISE[space]]*8
        else:
            choices.update(change)
        if number not in wanted:
            continue
        if tables is None:
            tables = likelihood_tables(point, kmax=5.0 if space == "real" else 20.0, space=space)
        model.activate()  # The last step's covariance set up the global structures for its own model.
        model.update(point, tables)
        result = covariance_from_model(model, point, tables, choices=choices, survey=survey, low=low).compute()
        cells = []
        for column, mine in (("gaussian", result["gaussian"]), ("non_gaussian", result["ssc"] + result["cng"])):
            ratio = np.diag(there[column])/np.diag(mine)
            cells.append(", ".join(f"{np.median(ratio[a:b][keep[a:b]]):.2f}" for a, b in BLOCKS[space].values()))
        lost = fit_scatter(slopes, used=result["total"], true=there["total"], keep=keep, priors=priors)
        error = np.sqrt(direction @ there_error(slopes, there["total"], keep, priors) @ direction)
        moved = (lost["scatter_over_error"]["omegam"], np.sqrt(direction @ lost["scatter"] @ direction)/error)
        reported = lost["error_reported"]["omegam"]/lost["error_true"]["omegam"]
        print(f"| {space} | {number} | {name} | {cells[0]} | {cells[1]} | {moved[0]:.2f} / {moved[1]:.2f} | "
              f"{reported:.3f} |", flush=True)


def there_error(slopes: dict, total: np.array, keep: np.array, priors: np.array) -> np.array:
    """The parameters' covariance under the file's covariance, with the priors."""
    from pycosmolike.fisher import fisher_matrix, invert
    return invert(fisher_matrix(slopes, total, keep=keep)[0] + priors)


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in BLOCKS:
        sys.exit(__doc__)
    more = sys.argv[3:]
    chosen = [a for a in more if a != "low"]
    main(sys.argv[1], sys.argv[2], "low" in more,
         [int(i) for i in chosen[0].split(",")] if chosen else list(range(len(STEPS))))
    sys.stdout.flush()
    os._exit(0)
