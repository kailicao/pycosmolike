"""The core's covariance at points moved one parameter at a time, from the C or the translation.

The core's own forecast (the Roman adapter and `cosmolike_notebook_utils.covariance`, as `cov_run.py` runs it) at
DC1's maximum-likelihood point with one parameter moved: the cosmology (Ωm, Ωb, H0, n_s, A_s), the first lens bin's
linear bias, the first source bin's photo-z shift (set through the interface after the forecast's setup, in the source
and the lens bins alike, as the `main` branch's forecast model ties them), and the Gaussian part's NLA alignments (A1 =
0.5 in every bin). The points are those of the `main` branch's `tests/cov_points.py` (its `forecast-*` points), whose
archives the comparison reads (`compare`): each part, at each point, against the C's own spread across builds.

Usage, from this folder (as cov_run.py: the checkouts and the builds through driver.py; COV_LOW=1 for low accuracy;
COV_BOOST=2, 4, or 8 for the configuration's refined accuracy, the reference's band):
    python cov_points.py run <c:VARIANT|py> <point> <out folder>
    python cov_points.py compare <reference folder> <other folder> [<third folder> ...]   # part by part
    python cov_points.py --list
"""
import json
import os
import sys

import numpy as np

import cov_run

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = ("gaussian", "ssc", "cng", "total")
POINTS = {
    "forecast-ml": {},
    "forecast-omegam": {"omegam": 0.02},
    "forecast-omegab": {"omegab": 0.005},
    "forecast-H0": {"H0": 2.0},
    "forecast-ns": {"ns": 0.02},
    "forecast-As": {"As_1e9": 0.1},
    "forecast-b1": {"roman_B1_1": 0.1},
    "forecast-dz1": {"DZ1": 0.02},
    "forecast-nla": {"gaussian": {"ia": "NLA", "A1": 0.5}},
}


def run(which, name, out):
    from cosmolike_notebook_utils.covariance.forecast import compute_forecast, gaussian_model, initialize_forecast
    ci = cov_run.driver.load(which)
    params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
    gaussian, dz1 = None, 0.0
    for k, v in POINTS[name].items():
        if k == "gaussian":
            gaussian = v
        elif k == "DZ1":
            dz1 = v
        else:
            params[k] = params[k] + v
    s = cov_run.settings_dc1(params)
    if os.environ.get("COV_BOOST"):  # The reference's band: the core's accuracy refined (configuration's boost).
        refined = cov_run.survey.configuration(accuracy_boost=int(os.environ["COV_BOOST"]))
        survey = ("cosmology", "lens_file", "source_file", "lens_density_arcmin2", "source_density_arcmin2",
                  "sigma_e_component", "bias")
        s.update({k: v for k, v in refined.items() if k not in survey})
    if gaussian is not None:
        s["gaussian"] = gaussian_model(gaussian=gaussian, nsource=8)
    initialize_forecast(interface=ci, settings=s, project=cov_run.driver.BUILD)
    if dz1:
        shift = np.zeros(8)
        shift[0] = dz1
        ci.set_nuisance_shear_photoz(shift)
        ci.set_nuisance_clustering_photoz(shift)
    res = compute_forecast(interface=ci, settings=s, space="real", backend=getattr(ci, "covariance", None))
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, f"{name}.npz"), **{k: np.asarray(res[k]) for k in PARTS + ("rows",)})
    print(f"{which} {name}: done", flush=True)
    os._exit(0)


def compare(folders):
    """Every other folder's archives against the first's, point by point and part by part: the largest relative
    change of a diagonal entry and the largest change in units of sqrt(C_ii C_jj) of the first's total. A point that
    a folder lacks, or whose archive has an entry that is not finite, is a row of its own, and the script then exits
    with 1."""
    if len(folders) < 2:
        sys.exit("cov_points.py compare: give a reference folder and at least one other")
    missing = 0
    ref = folders[0]
    # The folders' names, with as many of their parents' as tell them apart (.../a/results, .../b/results).
    paths = {f: os.path.abspath(f).split(os.sep) for f in folders}
    depth = 1
    while len({tuple(p[-depth:]) for p in paths.values()}) < len({tuple(p) for p in paths.values()}):
        depth += 1
    label = {f: os.sep.join(p[-depth:]) for f, p in paths.items()}

    def finite(archive):
        return all(np.all(np.isfinite(archive[k])) for k in PARTS)

    print("| Point | Folder | Part | Diagonal, largest relative | Whole matrix, largest in sqrt(C_ii C_jj) |")
    print("|---|---|---|---|---|")
    for name in POINTS:
        f0 = os.path.join(ref, f"{name}.npz")
        if not os.path.isfile(f0):
            print(f"| {name} | {label[ref]} | missing | | |")
            missing += 1
            continue
        a = np.load(f0)
        if not finite(a):
            print(f"| {name} | {label[ref]} | not finite | | |")
            missing += 1
            continue
        scale = np.sqrt(np.abs(np.outer(np.diag(a["total"]), np.diag(a["total"]))))
        for other in folders[1:]:
            f = os.path.join(other, f"{name}.npz")
            if not os.path.isfile(f):
                print(f"| {name} | {label[other]} | missing | | |")
                missing += 1
                continue
            b = np.load(f)
            if not finite(b):
                print(f"| {name} | {label[other]} | not finite | | |")
                missing += 1
                continue
            for k in PARTS:
                d = np.diag(a[k])
                keep = d != 0
                diag = np.max(np.abs(np.diag(b[k])[keep] - d[keep])/np.abs(d[keep]))
                whole = np.max(np.abs(b[k] - a[k])/scale)
                print(f"| {name} | {label[other]} | {k} | {diag:.2g} | {whole:.2g} |")
    if missing:
        sys.exit(1)


if __name__ == "__main__":
    if "--list" in sys.argv:
        print("\n".join(POINTS))
        sys.exit(0)
    if sys.argv[1] == "run":
        run(*sys.argv[2:5])
    compare(sys.argv[2:])
