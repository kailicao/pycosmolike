"""DC1's Fourier analysis in three versions of the bands, on the challenge's data and in forecasts:

- "averages": the vector and the covariance both on (2l + 1)-weighted band averages (`main`'s default);
- "centers": both at the bands' log-centered multipoles (the vector as CosmoLike's, the covariance's spectra held at
  the centers: `fourier_bands` "centers", the Gaussian part's center form);
- "DC1's mix": the vector at the centers, the covariance on averages, as CosmoLike computes the two.

At the challenge's input point (`tests/params/dc1_fourier_assumed_truth.json`), the covariance of the data vector's
model (`covariance_from_model`, full accuracy unless --low, massless neutrinos as its halo model requires) is
computed with each kind of band; the challenge's own covariance file is the fourth, for reference.

1. The data: the chi^2 of the challenge's Fourier data against each version's vector, under each version's
   covariance (and the challenge's file), on its mask.
2. The forecasts: the derivatives of both vectors in DC1's 31 parameters at that point (the plan of the Fisher paper's
   real-space reproduction, `tests/params/fisher_dc1_real.json`: its scales, steps, and schemes, with the biases'
   steps of `pycosmolike.fisher.forecast_steps`; the Fourier paper's own steps are not in its record), then each
   version's marginalized errors, with every parameter free and with the challenge's priors, against the "averages"
   version's.

Usage, from the repository's top folder, the inputs' folder in PYCOSMOLIKE_DATA:
    python dev/fourier_versions.py <out folder> [--low] [--names=roman_B1_1,...]   (--names: a quick check)
Writes `fourier_versions.json`, `fourier_versions.md`, and `fourier_versions.npz` (the covariances and derivatives).
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.join(HERE, "..", "tests")
VERSIONS = (("averages", "averages", "averages"), ("centers", "centers", "centers"),
            ("DC1's mix", "centers", "averages"))  # (name, the vector's bands, the covariance's)


def main(out, low, only=None):
    from pycosmolike import Config, Likelihood, Model
    from pycosmolike.cosmology.camb_run import likelihood_tables
    from pycosmolike.fisher import DataVectorFunction, forecast_steps, invert, planned_derivatives
    from pycosmolike.forecast import covariance_from_model
    data = os.environ["PYCOSMOLIKE_DATA"]
    os.makedirs(out, exist_ok=True)
    t0 = time.perf_counter()

    def config(bands):
        return Config.from_dataset(os.path.join(data, "fourier", "dc1_fourier"), "dc1.dataset",
                                   layout={"ggl_exclude": [[7, 0], [7, 1]], "fourier_bands": bands},
                                   twopoint={"adopt_limber_gs": 0, "adopt_limber_gg": 0})

    truth = json.load(open(os.path.join(TESTS, "params", "dc1_fourier_assumed_truth.json")))
    point = dict(truth, mnu=0.0)
    tables = {}

    def tables_at(p):
        key = tuple((k, float(p[k])) for k in DataVectorFunction.COSMOLOGY if k in p)
        if key not in tables:
            tables[key] = likelihood_tables(p, kmax=20.0, space="fourier")
        return tables[key]

    models = {b: Model.from_config(config(b)) for b in ("averages", "centers")}
    like = Likelihood.from_config(config("centers"), models["centers"].layout)
    keep = np.flatnonzero(np.asarray(like.mask) > 0)
    d = np.asarray(like.data)

    # The covariances at the point, one per kind of band.
    covs, records = {}, {}
    for bands in ("averages", "centers"):
        m = models[bands]
        m.activate()
        m.update(point, tables_at(point))
        tick = time.perf_counter()
        c = covariance_from_model(m, low=low, choices={"fourier_bands": bands})
        res = c.compute(space="fourier")
        covs[bands] = np.asarray(res["total"])
        records[bands] = {"seconds": time.perf_counter() - tick,
                          "differences": [x for x in c.differences if x["aspect"] == "Fourier bands"]}
        print(f"covariance, {bands}: {records[bands]['seconds']:.1f} s", flush=True)
    covs["challenge's file"] = np.asarray(like.cov)

    # 1. The data.
    vectors = {}
    for bands, m in models.items():
        m.activate()
        m.update(truth, tables_at(truth))
        vectors[bands] = np.asarray(m.compute_data_vector())
    chi2 = {}
    for vec in ("averages", "centers"):
        r = (vectors[vec] - d)[keep]
        for cov_name, C in covs.items():
            chi2[f"vector {vec}, covariance {cov_name}"] = float(r @ np.linalg.solve(C[np.ix_(keep, keep)], r))
    print(json.dumps(chi2, indent=1), flush=True)

    # 2. The forecasts.
    plan = json.load(open(os.path.join(TESTS, "params", "fisher_dc1_real.json")))
    # The Fisher paper's 31 parameters in the plan's order (tests/fisher_table1.py's), the five cosmological first.
    ALL = list(plan["steps"])
    COSMOLOGY = ALL[:5]
    fa = DataVectorFunction(models["averages"], tables_at)
    fc = DataVectorFunction(models["centers"], tables_at)
    n = models["averages"].layout.ndata

    def both(p):
        return np.concatenate([fa(p), fc(p)])

    names = [p for p in ALL if only is None or p in only]
    derivs = planned_derivatives(both, point, plan["ref_scale"], {p: forecast_steps(plan)[p] for p in names},
                                 regression=tuple(COSMOLOGY))
    D = {"averages": np.array([derivs[p][:n] for p in names]), "centers": np.array([derivs[p][n:] for p in names])}
    priors = np.diag([1.0/plan["prior_scale"][p]**2 if p.startswith(("roman_DZ_S", "roman_M")) else 0.0
                      for p in names])
    errors = {}
    for name, vec, cov in VERSIONS:
        M = D[vec][:, keep]
        F = M @ invert(covs[cov][np.ix_(keep, keep)]) @ M.T
        errors[name] = {"free": np.sqrt(np.diag(invert(F))).tolist(),
                        "priors": np.sqrt(np.diag(invert(F + priors))).tolist()}
    lines = ["| Parameter | " + " | ".join(f"{v[0]}, free | {v[0]}, priors" for v in VERSIONS[1:]) + " |",
             "|---" * (1 + 2*(len(VERSIONS) - 1)) + "|"]
    for i, p in enumerate(names):
        row = [p]
        for name, _, _ in VERSIONS[1:]:
            for kind in ("free", "priors"):
                row.append(f"{errors[name][kind][i]/errors['averages'][kind][i] - 1:+.2%}")
        lines.append("| " + " | ".join(row) + " |")
    text = ("Each version's marginalized errors against the \"averages\" version's.\n\n" + "\n".join(lines) + "\n\n"
            + "The chi^2 of the challenge's data at its input point.\n\n"
            + "| Vector | Covariance | chi^2 |\n|---|---|---|\n"
            + "\n".join(f"| {k.split(', ')[0][7:]} | {k.split(', ')[1][11:]} | {v:.2f} |" for k, v in chi2.items())
            + f"\n\n{keep.size} entries kept.\n")
    open(os.path.join(out, "fourier_versions.md"), "w").write(text)
    print(text, flush=True)
    json.dump({"low": low, "chi2": chi2, "errors": errors, "names": names, "covariances": records,
               "seconds": time.perf_counter() - t0}, open(os.path.join(out, "fourier_versions.json"), "w"), indent=1,
              default=str)
    np.savez(os.path.join(out, "fourier_versions.npz"), cov_averages=covs["averages"], cov_centers=covs["centers"],
             D_averages=D["averages"], D_centers=D["centers"], keep=keep)


if __name__ == "__main__":
    names_given = [a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--names=")]
    main(sys.argv[1], "--low" in sys.argv, names_given[0] if names_given else None)
