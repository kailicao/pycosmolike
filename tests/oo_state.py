"""Snapshot CosmoLike's global state after the setup and one point (legacy driver or Model), or compare two snapshots.

Usage: python oo_state.py <repo> legacy|model <out.pkl>
       python oo_state.py compare <a.pkl> <b.pkl>
The cache keys (fields named random*) are left out: they are random draws.
"""
import json
import os
import pickle
import sys

import numpy as np


def snapshot():
    from pycosmolike.legacy.cosmolike import generic_interface as gi
    from pycosmolike.legacy.cosmolike import structs
    snap = {}
    for name in ("like", "cosmology", "tomo", "redshift", "survey", "pdeltaparams", "nuisance", "cmb", "limits",
                 "Ntable", "FPTbias", "FPTIA"):
        for k, v in vars(getattr(structs, name)).items():
            if "random" in k: continue
            snap[f"{name}.{k}"] = v
    for cls in ("IP", "PointMass"):
        inst = getattr(gi, cls).get_instance()
        for k, v in vars(inst).items():
            snap[f"{cls}.{k}"] = v
    return snap


def same(a, b):
    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            a, b = np.asarray(a), np.asarray(b)
            if a.dtype == object or b.dtype == object:
                return a.shape == b.shape and all(same(x, y) for x, y in zip(a.ravel(), b.ravel()))
            return bool(a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
            return True
        return bool(a == b)
    except Exception as e:  # noqa: BLE001
        return f"uncomparable: {e}"


if sys.argv[1] == "compare":
    A, B = (pickle.load(open(p, "rb")) for p in sys.argv[2:4])
    bad = [k for k in sorted(set(A) | set(B)) if k not in A or k not in B or same(A[k], B[k]) is not True]
    print(f"{len(A)} vs {len(B)} fields; {len(bad)} differ" + "".join(f"\n  {k}" for k in bad))
    sys.exit(0)

repo, which, out = sys.argv[1:4]
sys.path.insert(0, os.path.join(repo, "tests"))
sys.path.insert(0, repo)
import driver  # noqa: E402
B = os.environ["PYCOSMOLIKE_BUILD"]
FOLDER, CAMB = os.path.join(B, "dc1_real"), os.path.join(B, "camb_dc1_real_ml.npz")
PARAMS = json.load(open(os.path.join(repo, "tests/params/dc1_real_ml.json")))
if which == "legacy":
    ci = driver.load("py")
    driver.initialize(ci, driver.read_dataset(FOLDER, "dc1.dataset"))
    driver.set_params(ci, CAMB, PARAMS)
else:
    from pycosmolike.config import Config
    from pycosmolike.model import Model
    cfg = Config.from_dataset(FOLDER, "dc1.dataset")
    m = Model.from_config(cfg)
    try:
        from pycosmolike.likelihood import Likelihood
        Likelihood.from_config(cfg, m.layout).apply()
    except ImportError:
        pass
    m.update(PARAMS, dict(np.load(CAMB)))
snap = {}
for k, v in snapshot().items():
    try:
        pickle.dumps(v); snap[k] = v
    except Exception:  # noqa: BLE001
        snap[k] = repr(type(v))
pickle.dump(snap, open(out, "wb"))
print(f"{len(snap)} fields -> {out}")
