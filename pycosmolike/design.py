"""A design of points: the data vector (and, optionally, the covariance) at many points of parameter space, for an
emulator's training set or a study of a likelihood's shape.

Functions
---------
latin_hypercube : A Latin hypercube in given bounds (each parameter's range cut into n equal strata, one point in each).
run_design : The data vector at each point, one archive per point, resumed after a cut.
read_design : The points and data vectors of a finished (or partial) design, in the points' order.

Notes
-----
Each point is written to `<out>/point_<index>.npz` (its parameters, the data vector, CAMB's sigma_8, and, with
`covariance`, the model's covariance there) by a write to a temporary file then a rename, so an archive is either
whole or absent: a run that is cut and started again computes only the points whose archives are missing. Points can
be shared among processes by `part` (process i of n computes the points whose index is i modulo n), so that a design
runs with one thread per process, the package's preferred parallelism. The tables are CAMB's at each point
(`likelihood_tables`), or another provider's (`tables`).

"""

import json
import os

import numpy as np


def latin_hypercube(bounds: dict, n: int, seed=None) -> list:
    """A Latin hypercube: each parameter's range cut into n equal strata, one point in each, the strata paired at
    random across parameters.

    Parameters
    ----------
    bounds : dict
        name -> (low, high).
    n : int
        The number of points.
    seed : int, np.random.Generator, or None

    Returns
    -------
    list of dict
        n points, name -> value.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    n = int(n)
    if n < 1:
        raise ValueError("latin_hypercube: n must be at least 1")
    columns = {}
    for name, (low, high) in bounds.items():
        if not high > low:
            raise ValueError(f"latin_hypercube: the bounds of {name} are not increasing")
        u = (rng.permutation(n) + rng.random(n))/n
        columns[name] = low + (high - low)*u
    return [{name: float(columns[name][i]) for name in bounds} for i in range(n)]


def _path(out: str, index: int) -> str:
    return os.path.join(out, f"point_{index:06d}.npz")


def run_design(model, points: list, out: str, base: dict = None, tables=None, covariance: dict = None,
               part: tuple = (0, 1), progress=None) -> list:
    """The data vector at each point of a design, one archive per point, skipping points already written.

    Parameters
    ----------
    model : Model
        The data vector's model (`Model.from_config`).
    points : list of dict
        The design's points; each is laid over `base`.
    out : str
        The folder of the archives (made if missing); `design.json` there records the points and `base`.
    base : dict, optional
        The parameters every point shares (the nuisance parameters, say).
    tables : callable, optional
        tables(params) -> the tables `Model.update` takes; by default CAMB's (`likelihood_tables`, with its defaults).
    covariance : dict, optional
        If given, the keyword arguments of `forecast.covariance_from_model` (such as `low` and `choices`): the model's
        covariance at each point (`covariance_at` after the first) is written with the vector, as `cov_total`, and its
        parts.
    part : (int, int), default: (0, 1)
        (i, n): compute the points whose index is i modulo n.
    progress : callable, optional
        progress(index, seconds) after each point computed.

    Returns
    -------
    list of int
        The indices computed by this call.
    """
    import time
    from pycosmolike.cosmology.camb_run import likelihood_tables
    os.makedirs(out, exist_ok=True)
    base = dict(base or {})
    record = os.path.join(out, "design.json")
    entry = {"base": base, "points": points}
    if os.path.exists(record):
        if json.load(open(record)) != json.loads(json.dumps(entry)):
            raise ValueError(f"run_design: {record} holds another design; use another folder")
    else:
        tmp = record + f".{os.getpid()}.tmp"
        json.dump(entry, open(tmp, "w"), indent=1)
        os.replace(tmp, record)
    i, n = part
    tables = tables or likelihood_tables
    cov = None
    done = []
    for index, point in enumerate(points):
        if index % n != i or os.path.exists(_path(out, index)):
            continue
        started = time.perf_counter()
        params = dict(base, **point)
        t = tables(params)
        model.activate()
        model.update(params, t)
        arrays = {"vector": np.asarray(model.compute_data_vector(), dtype=float)}
        if "sigma8" in t:
            arrays["sigma8"] = np.float64(t["sigma8"])
        if covariance is not None:
            from pycosmolike.forecast import covariance_at, covariance_from_model
            if cov is None:
                cov = covariance_from_model(model, params, t, **covariance)
            else:
                covariance_at(cov, params, t)
            res = cov.compute(space=str(model.cfg.layout.space))
            for k in ("gaussian", "ssc", "cng", "total"):
                arrays["cov_" + k] = np.asarray(res[k])
            model.activate()
        names = sorted(params)
        arrays["param_names"] = np.array(names)
        arrays["param_values"] = np.array([float(params[k]) for k in names])
        tmp = _path(out, index) + f".{os.getpid()}.tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, _path(out, index))
        done.append(index)
        if progress is not None:
            progress(index, time.perf_counter() - started)
    return done


def read_design(out: str) -> dict:
    """The design's points and the data vectors written so far.

    Returns
    -------
    dict
        `points` (list of dict, all the design's), `index` (the points with an archive), `vectors`
        `(len(index), ndata)`, and `sigma8` (NaN where absent).
    """
    entry = json.load(open(os.path.join(out, "design.json")))
    index, vectors, sigma8 = [], [], []
    for k in range(len(entry["points"])):
        path = _path(out, k)
        if not os.path.exists(path):
            continue
        z = np.load(path)
        index.append(k)
        vectors.append(z["vector"])
        sigma8.append(float(z["sigma8"]) if "sigma8" in z.files else np.nan)
    return {"points": entry["points"], "base": entry["base"], "index": np.array(index, dtype=int),
            "vectors": np.array(vectors), "sigma8": np.array(sigma8)}
