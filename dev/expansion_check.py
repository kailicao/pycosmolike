"""The covariance expanded around DC1's real-space point against the covariance computed directly, at offsets of the
cosmology in Omega_m and A_s: against each other, close to the degenerate direction, and one at a time.

Each point's covariance is a run of its own, so that they can go side by side:
    python dev/expansion_check.py list                 the runs' names, one per line
    python dev/expansion_check.py run <folder> <name>  one covariance, full accuracy (about 12 core-minutes)
    python dev/expansion_check.py compare <folder> <mask file>
From the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA.

`compare` gives, for the expansions of C and of its inverse to first and second order, the error of a fit with the
expansion in place of the covariance itself, for data drawn at the offset point: the mean change of the chi^2,
tr(C_exp^-1 C) - N (zero where they agree), the change of ln det C, and the extreme eigenvalues of (C_exp, C). Beside
them, the same for the covariance held at the center, and for the cheaper ways of following the cosmology: the
Gaussian part alone, the variances alone (the correlation held), the super-sample part's shells alone, the Gaussian and
super-sample parts with the connected one held, and the rescaling A C A, A the ratio of the two data vectors.
"""
import json
import os
import sys

import numpy as np
from scipy.linalg import eigvalsh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from pycosmolike.fisher import CovarianceExpansion, derivative, second_derivatives

STEPS = {"omegam": 0.004, "As_1e9": 0.04}
# Offsets (omegam, As_1e9): Omega_m and A_s against each other ("along"), and each alone. A unit is about 0.6 of the
# marginalized error of Omega_m from DC1's 3x2pt, 0.0040, so that 1, 2, and 5 are 0.6, 1.2, and 3 errors; "far" is 10.
OFFSETS = {"along-5": (-0.012, 0.12), "along-2": (-0.005, 0.05), "along-1": (-0.0025, 0.025),
           "along+1": (0.0025, -0.025), "along+2": (0.005, -0.05), "along+5": (0.012, -0.12),
           "om+5": (0.012, 0.0), "om-5": (-0.012, 0.0), "as+5": (0.0, 0.12), "as-5": (0.0, -0.12),
           "far": (0.04, -0.3)}


def stencil() -> dict:
    """The offsets that `derivative` and `second_derivatives` evaluate, by name."""
    h, k = STEPS["omegam"], STEPS["As_1e9"]
    out = {"center": (0.0, 0.0)}
    out.update({f"h{i:+d}": (i*h, 0.0) for i in (-2, -1, 1, 2)})
    out.update({f"k{i:+d}": (0.0, i*k) for i in (-2, -1, 1, 2)})
    out.update({f"hk{i:+d}{j:+d}": (i*h, j*k) for i in (-1, 1) for j in (-1, 1)})
    return out


def main() -> None:
    with open(os.path.join(HERE, "..", "tests", "params", "dc1_real_assumed_truth.json")) as f:
        point = json.load(f)
    points = {**stencil(), **OFFSETS}
    if sys.argv[1:] == ["list"]:
        print("\n".join(points))
        return
    folder = sys.argv[2]
    if sys.argv[1] == "run":
        from pycosmolike import Config, Model
        from pycosmolike.cosmology.camb_run import likelihood_tables
        from pycosmolike.forecast import covariance_from_model
        name = sys.argv[3]
        moved = dict(point, omegam=point["omegam"] + points[name][0], As_1e9=point["As_1e9"] + points[name][1])
        tables = likelihood_tables(moved)
        model = Model.from_config(Config.roman_real(os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real")))
        model.update(moved, tables)
        vector = np.array(model.compute_data_vector())
        parts = covariance_from_model(model, moved, tables, choices={"neutrinos": "cb"}).compute()
        np.savez(os.path.join(folder, f"{name}.npz"), vector=vector,
                 **{part: parts[part] for part in ("gaussian", "ssc", "cng", "total", "ssc_shell", "ssc_weight")})
        sys.stdout.flush()
        os._exit(0)
    keep = np.loadtxt(sys.argv[3])[:, 1] > 0.5
    kept = np.ix_(keep, keep)
    table = {tuple(np.round(offset, 9)): name for name, offset in stencil().items()}

    def covariance(params):
        offset = tuple(np.round((params["omegam"] - point["omegam"], params["As_1e9"] - point["As_1e9"]), 9) + 0.0)
        return load(table[offset])["total"]

    def load(name):
        with np.load(os.path.join(folder, f"{name}.npz")) as archive:
            return {part: archive[part] for part in archive.files}

    base = load("center")
    center = base["total"]
    first = {name: derivative(covariance, point, name, step) for name, step in STEPS.items()}
    second = second_derivatives(covariance, point, STEPS, center=center)
    forms = {"held at the center": lambda params: center,
             "C, first order": CovarianceExpansion(point, center, first),
             "C, second order": CovarianceExpansion(point, center, first, second),
             "inverse, first order": CovarianceExpansion(point, center, first, inverse=True, keep=keep),
             "inverse, second order": CovarianceExpansion(point, center, first, second, inverse=True, keep=keep)}
    print("| Offset | Omega_m | A_s 1e9 | Expansion | Mean chi^2 change | ln det change | Eigenvalues: smallest | "
          "largest |\n|---|---|---|---|---|---|---|---|")
    for name, offset in OFFSETS.items():
        params = {"omegam": point["omegam"] + offset[0], "As_1e9": point["As_1e9"] + offset[1]}
        there = load(name)
        direct = there["total"][kept]
        bars, ratio = np.sqrt(np.diag(there["total"])/np.diag(center)), there["vector"]/base["vector"]
        cheap = {"Gaussian part alone": there["gaussian"] + base["ssc"] + base["cng"],
                 "variances alone": center*np.outer(bars, bars),
                 "shells alone": base["gaussian"] + base["cng"]
                 + (there["ssc_shell"]*base["ssc_weight"]) @ there["ssc_shell"].T,
                 "connected part held": there["gaussian"] + there["ssc"] + base["cng"],
                 "rescaled by the vector": center*np.outer(ratio, ratio)}
        matrices = {**{form: function(params) for form, function in forms.items()}, **cheap}
        for form, matrix in matrices.items():
            matrix = matrix[kept]
            # The generalized eigenvalues of the expansion against the covariance (of the inverse, their inverses).
            values = 1/eigvalsh(matrix, np.linalg.inv(direct)) if "inverse" in form else eigvalsh(matrix, direct)
            chi2 = np.sum(1/values - 1) if values.min() > 0 else np.nan
            logdet = np.sum(np.log(values)) if values.min() > 0 else np.nan
            print(f"| {name} | {offset[0]:+.4f} | {offset[1]:+.3f} | {form} | {chi2:.3g} | {logdet:.3g} "
                  f"| {values.min():.6f} | {values.max():.6f} |", flush=True)


if __name__ == "__main__":
    main()
