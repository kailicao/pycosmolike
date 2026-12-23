"""The covariance with an HOD's galaxies on DC1's real-space configuration, and whether it is positive definite.

The data vector's model with an HOD (`tracers.include_HOD_GX` 1, Limber galaxy spectra) at DC1's maximum-likelihood
point with massless neutrinos, and three covariances of it (`covariance_from_model`):

- "bias": the linear biases' galaxies, the reference;
- "hod": the HOD's galaxies (`galaxies` "model"), the connected part with the large-scale biases;
- "one_halo": the same, the connected part with the HOD's own one-halo term (`hod_connected` "one_halo").

The lens fields' shot noise is the survey's, or with --hod-noise the HOD's own (`lens_noise` "hod"). For each: the
smallest eigenvalue of the correlation matrix of the total and of the Gaussian part, and of each probe's block; the
diagonal against "bias" (median and range by probe); each part's time.

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA (`dc1_real/`):
    python dev/hod_covariance.py <hod.json> <out.json> [--hod-noise] [--low]
<hod.json>: the HOD's parameters in `tests/params/hod_gx.json`'s form (that file, or `dev/hod_fit.py`'s fit).
Writes <out.json>, and the three totals and the Gaussian parts to <out>.npz.

Functions
---------
smallest : The smallest eigenvalue of a covariance's correlation matrix.
main : The three covariances and their record.

"""

import json
import os
import sys
import time

import numpy as np

from pycosmolike.config import Config
from pycosmolike.cosmology.camb_run import likelihood_tables
from pycosmolike.forecast import covariance_from_model
from pycosmolike.model import Model

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ("xi+", "xi-", "gammat", "w")


def smallest(c: np.ndarray) -> float:
    """The smallest eigenvalue of the correlation matrix of the covariance `c`.

    """

    sigma = np.sqrt(np.abs(np.diag(c)))
    return float(np.linalg.eigvalsh(c/np.outer(sigma, sigma))[0])


def main(hod_file: str, out: str, hod_noise: bool, low: bool) -> None:
    """The three covariances of the model with the HOD of `hod_file`; writes `out` and its NPZ.

    """

    with open(os.path.join(HERE, "..", "tests", "params", "dc1_real_ml.json")) as f:
        p = json.load(f)
    with open(hod_file) as f:
        p.update(json.load(f))
    p["mnu"] = 0.0  # The covariance's forecast requires massless neutrinos.
    cfg = Config.from_dataset(os.path.join(os.environ["PYCOSMOLIKE_DATA"], "dc1_real"), "dc1.dataset",
                              tracers={"include_HOD_GX": 1}, twopoint={"adopt_limber_gs": 1, "adopt_limber_gg": 1})
    model = Model.from_config(cfg)
    model.update(p, likelihood_tables(p, kmax=5.0))
    noise = {"lens_noise": "hod"} if hod_noise else {}
    cases = (("bias", {}), ("hod", {"galaxies": "model", **noise}),
             ("one_halo", {"galaxies": "model", "hod_connected": "one_halo", **noise}))
    res = {"hod": os.path.basename(hod_file), "lens_noise": "hod" if hod_noise else "survey", "low": low}
    arrays = {}
    for name, choices in cases:
        t0 = time.perf_counter()
        r = covariance_from_model(model, low=low, choices=choices).compute()
        seconds = time.perf_counter() - t0
        probe = np.asarray(r["rows"])[:, 0].repeat(len(r["coordinate"]))
        entry = {"seconds": seconds, "smallest_total": smallest(r["total"]),
                 "smallest_gaussian": smallest(r["gaussian"]),
                 "smallest_by_probe": {NAMES[k]: smallest(r["total"][np.ix_(probe == k, probe == k)])
                                       for k in range(len(NAMES))}}
        if name != "bias":
            ratio = np.diag(r["total"])/np.diag(arrays["bias_total"])
            entry["diagonal_over_bias"] = {NAMES[k]: [float(np.median(ratio[probe == k])),
                                                      float(ratio[probe == k].min()), float(ratio[probe == k].max())]
                                           for k in range(len(NAMES))}
            entry["hod_bias"] = np.asarray(r["hod_bias"]).tolist()
            if "hod_noise" in r:
                entry["lens_noise"] = np.asarray(r["hod_noise"]).tolist()
        arrays[f"{name}_total"], arrays[f"{name}_gaussian"] = r["total"], r["gaussian"]
        res[name] = entry
        print(name, json.dumps(entry), flush=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    np.savez(os.path.splitext(out)[0] + ".npz", **arrays)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--hod-noise" in sys.argv, "--low" in sys.argv)
