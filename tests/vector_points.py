"""The real-space data vector at points spread over the prior, against the C's: DC1's 3x2pt vector at the points of a
Latin hypercube in 31 parameters, computed by the classes and by CosmoLike's C from the same CAMB tables.

The points fill the ranges of the challenge's example chain (EXAMPLE_MCMC.yaml): its bounds for the cosmology
(Omega_m 0.1 to 0.6), the biases, and the alignments, and three standard deviations of its Gaussian priors for the
photo-z shifts and the calibration (`RANGES`). At each point the difference is measured as Delta chi^2 under DC1's
covariance on the mask's kept entries, and as its largest entry in error bars.

The C's vectors come from the branch `legacy` (its tests/vector_points.py, on the same folder), which also runs the
translation. No reference is frozen: the tables depend on CAMB's version, so both sides are run on the same tables.

Usage, from this folder (the inputs' folder in PYCOSMOLIKE_DATA, `dc1_real/`):
    python vector_points.py points <folder> [number] [part parts]   # the points (JSON) and their CAMB tables
    python vector_points.py run <folder>                            # the classes' vectors, <folder>/classes.npy
    python vector_points.py compare <folder> <reference.npy> [<other.npy>]  # against the C's; other: the classes'
"""
import json
import os
import sys

import numpy as np

SEED = 20261222
NUMBER = 100
MNU = 0.06  # eV, the challenge's.
DCHI2_MAX = 1e-3  # A vector this close moves no fit; the builds of the C agree far better (docs/checks/real-space.md).
RANGES = {"As_1e9": (1.1, 2.8), "ns": (0.87, 1.07), "H0": (60.0, 76.0), "omegab": (0.04, 0.055), "omegam": (0.1, 0.6)}
RANGES.update({f"roman_DZ_S{i}": (-0.009, 0.009) for i in range(1, 9)})
RANGES.update({f"roman_M{i}": (-0.015, 0.015) for i in range(1, 9)})
RANGES.update({"roman_A1_1": (-5.0, 5.0), "roman_A1_2": (-5.0, 5.0)})
RANGES.update({f"roman_B1_{i}": (0.8, 4.0 if i == 8 else 3.0) for i in range(1, 9)})


def hypercube(number):
    """The points: in each parameter, one in each of `number` equal cells of its range, the cells paired at random."""
    rng = np.random.default_rng(SEED)
    cells = np.array([rng.permutation(number) for _ in RANGES])
    unit = (cells + rng.random(cells.shape)) / number
    return [{name: float(lo + (hi - lo) * u) for (name, (lo, hi)), u in zip(RANGES.items(), column)}
            for column in unit.T]


def points(folder, number=NUMBER, part=0, parts=1):
    """Write each point's parameters and CAMB tables; a cosmology that CAMB refuses is named and left out."""
    from pycosmolike.cosmology.camb_run import likelihood_tables
    os.makedirs(folder, exist_ok=True)
    for i, params in enumerate(hypercube(number)):
        if i % parts != part:
            continue
        try:
            tables = likelihood_tables(dict(params, mnu=MNU))
        except Exception as error:  # CAMB's own errors, of several types.
            print(f"point {i:03d}: CAMB refuses it: {str(error).splitlines()[0]}", flush=True)
            continue
        np.savez(os.path.join(folder, f"{i:03d}.npz"), **tables)
        with open(os.path.join(folder, f"{i:03d}.json"), "w") as f:
            json.dump(params, f, indent=1)


def names(folder):
    """The points in the folder, in order: those whose parameters and tables are both there."""
    return sorted(f[:-5] for f in os.listdir(folder)
                  if f.endswith(".json") and os.path.exists(os.path.join(folder, f[:-5] + ".npz")))


def setup():
    """DC1's model and likelihood in real space."""
    from pycosmolike.config import Config
    from pycosmolike.likelihood import Likelihood
    from pycosmolike.model import Model
    config = Config.from_dataset(os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real"), "dc1.dataset")
    model = Model.from_config(config)
    like = Likelihood.from_config(config, model.layout)
    like.apply()
    return model, like


def run(folder):
    """The classes' vector at every point, in one process, as a chain computes them."""
    model, like = setup()
    vectors = []
    for name in names(folder):
        with open(os.path.join(folder, name + ".json")) as f:
            model.update(json.load(f), dict(np.load(os.path.join(folder, name + ".npz"))))
        vectors.append(model.compute_data_vector(like.mask).copy())
    np.save(os.path.join(folder, "classes.npy"), np.array(vectors))
    print(f"{len(vectors)} vectors -> {folder}/classes.npy")


def compare(folder, reference, other=None):
    """Each point's Delta chi^2 and largest difference in error bars; exit 1 for a point beyond `DCHI2_MAX`."""
    unused, like = setup()
    keep = like.mask != 0
    inverse = np.linalg.inv(like.cov_sqzd)
    error = np.sqrt(np.diag(like.cov_sqzd))
    ours = np.load(other or os.path.join(folder, "classes.npy"))
    theirs = np.load(reference)
    points_ = names(folder)
    if not len(ours) == len(theirs) == len(points_):
        sys.exit(f"FAILED: {len(ours)} and {len(theirs)} vectors for {len(points_)} points")
    if not (np.isfinite(ours).all() and np.isfinite(theirs).all()):
        sys.exit("FAILED: a vector that is not finite")
    if not np.abs(theirs).max(axis=1).all():
        sys.exit("FAILED: a vector of zeros")
    d = (ours - theirs)[:, keep]
    dchi2 = np.einsum("ni,ij,nj->n", d, inverse, d)
    largest = np.max(np.abs(d) / error, axis=1)
    order = np.argsort(dchi2)[::-1]
    print(f"{len(ours)} points: Delta chi^2 median {np.median(dchi2):.2e}, largest {dchi2.max():.2e}; the largest "
          f"difference {largest.max():.2e} of an error bar")
    for i in order[:5]:
        with open(os.path.join(folder, points_[i] + ".json")) as f:
            p = json.load(f)
        worst = int(np.flatnonzero(keep)[np.argmax(np.abs(d[i]) / error)])
        print(f"  {points_[i]}: Delta chi^2 {dchi2[i]:.2e}, {largest[i]:.2e} of an error bar at entry {worst}; "
              + ", ".join(f"{k} {p[k]:.4g}" for k in ("omegam", "As_1e9", "H0", "ns", "omegab", "roman_A1_1")))
    if dchi2.max() > DCHI2_MAX:
        sys.exit(f"FAILED: {np.sum(dchi2 > DCHI2_MAX)} points beyond Delta chi^2 {DCHI2_MAX:g}")
    print("PASS")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    what = sys.argv[1]
    if what == "points":
        points(sys.argv[2], *(int(v) for v in sys.argv[3:]))
    elif what == "run":
        run(sys.argv[2])
    elif what == "compare":
        compare(*sys.argv[2:])
    else:
        sys.exit(f"unknown step: {what}")
