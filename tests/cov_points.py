"""The covariance at points moved one parameter at a time: frozen references, and archives to compare with the core.

Each point is DC1's maximum-likelihood point (params/dc1_real_ml.json) with one parameter moved (`POINTS`), its
covariance at low accuracy (unless COV_FULL is set) by one of two ways:

- `forecast` (the C's choices, `covariance_from_forecast` with `roman_dc1_settings`): the cosmology (Ωm, Ωb, H0,
  n_s, A_s), the first lens bin's linear bias, the first source bin's photo-z shift (moved in the forecast's model,
  `model.update`, the lens bins' shifts with it, as the forecast's model ties them), and the Gaussian part's NLA
  alignments (A1 = 0.5 in every bin). The core's forecast takes the same points (the branch `legacy`, its
  `tests/cov_points.py`), so that each part is compared with the core's at every point.
- `model` (one model with the data vector, `covariance_from_model`, massless neutrinos): the ML point, and the
  first source bin's photo-z shift, its shear calibration, and the alignments' amplitude and redshift slope moved.

Each archive's parts are frozen as the SHA-256 of their bytes (references/covariance_points.json, under "low" or
"full"); `REFREEZE=1` writes them from the run.

Usage, from this folder or the top one (the inputs' folder in PYCOSMOLIKE_DATA, `dc1_real/`; one process per point):
    python cov_points.py run <point> <out folder>
    python cov_points.py check <out folder>        # every point's archive against the frozen hashes
    python cov_points.py --list
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REFERENCE = os.path.join(HERE, "references", "covariance_points.json")
PARTS = ("gaussian", "ssc", "cng", "total")

# Point -> (way, the moves): a number is added to the ML point's parameter; "gaussian" replaces the forecast's
# Gaussian model; "DZ1" moves the first source bin's photo-z shift (and the tied lens bins').
POINTS = {
    "forecast-ml": ("forecast", {}),
    "forecast-omegam": ("forecast", {"omegam": 0.02}),
    "forecast-omegab": ("forecast", {"omegab": 0.005}),
    "forecast-H0": ("forecast", {"H0": 2.0}),
    "forecast-ns": ("forecast", {"ns": 0.02}),
    "forecast-As": ("forecast", {"As_1e9": 0.1}),
    "forecast-b1": ("forecast", {"roman_B1_1": 0.1}),
    "forecast-dz1": ("forecast", {"DZ1": 0.02}),
    "forecast-nla": ("forecast", {"gaussian": {"ia": "NLA", "A1": 0.5}}),
    "model-ml": ("model", {}),
    "model-dz1": ("model", {"roman_DZ_S1": 0.02}),
    "model-m1": ("model", {"roman_M1": 0.05}),
    "model-a1": ("model", {"roman_A1_1": 0.3}),
    "model-eta": ("model", {"roman_A1_2": 0.5}),
}


def point_params(name):
    """The point's parameters (the ML point with its move), and the forecast's Gaussian model and photo-z shift."""
    params = json.load(open(os.path.join(HERE, "params", "dc1_real_ml.json")))
    way, moves = POINTS[name]
    gaussian, dz1 = None, 0.0
    for k, v in moves.items():
        if k == "gaussian":
            gaussian = v
        elif k == "DZ1":
            dz1 = v
        else:
            params[k] = params[k] + v
    return way, params, gaussian, dz1


def run(name, out):
    from pycosmolike.forecast import covariance_from_forecast, covariance_from_model, roman_dc1_settings
    data = os.environ["PYCOSMOLIKE_DATA"]
    low = not os.environ.get("COV_FULL")
    way, params, gaussian, dz1 = point_params(name)
    if way == "forecast":
        s = roman_dc1_settings(params, low=low)
        if gaussian is not None:
            from pycosmolike.covariance import gaussian_model
            s["gaussian"] = gaussian_model(gaussian=gaussian, nsource=8)
        cov = covariance_from_forecast(s, data)
        if dz1:
            last, tables = cov.model._last
            cov.model.update(dict(last, forecast_DZ_S1=dz1), tables)
    else:
        from pycosmolike.config import Config
        from pycosmolike.cosmology.camb_run import likelihood_tables
        from pycosmolike.model import Model
        model = Model.from_config(Config.roman_real(os.path.join(data, "dc1_real")))
        tables = likelihood_tables(dict(params, mnu=0.0))
        model.update(params, tables)
        cov = covariance_from_model(model, tables=tables, low=low)
    res = cov.compute()
    os.makedirs(out, exist_ok=True)
    np.savez(os.path.join(out, f"{name}.npz"), **{k: np.asarray(res[k]) for k in PARTS + ("rows",)})
    print(f"{name}: done", flush=True)


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest() + f" {a.dtype} {list(a.shape)}"


def check(out):
    level = "full" if os.environ.get("COV_FULL") else "low"
    frozen = json.load(open(REFERENCE)) if os.path.isfile(REFERENCE) else {}
    got = {}
    for name in POINTS:
        f = os.path.join(out, f"{name}.npz")
        if os.path.isfile(f):
            r = np.load(f)
            got[name] = {k: digest(r[k]) for k in PARTS}
    if os.environ.get("REFREEZE"):
        frozen[level] = got
        json.dump(frozen, open(REFERENCE, "w"), indent=1, sort_keys=True)
        print(f"Frozen: {len(got)} points at {level} accuracy -> {REFERENCE}")
    ref = frozen.get(level, {})
    bad = [f"{n}:{k}" for n in ref for k in PARTS if n not in got or got[n][k] != ref[n][k]]
    missing = [n for n in POINTS if n not in ref]
    print(f"{len(ref)} points frozen at {level} accuracy; " + ("ALL IDENTICAL" if not bad else f"DIFFERENT: {bad}")
          + (f"; not frozen: {missing}" if missing else ""), flush=True)
    return not bad


if __name__ == "__main__":
    if "--list" in sys.argv:
        print("\n".join(POINTS))
        sys.exit(0)
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
        os._exit(0)
    os._exit(0 if check(sys.argv[2]) else 1)
